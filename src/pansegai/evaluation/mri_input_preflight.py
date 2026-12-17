"""Metadata-only checks for future sequence-matched T2 evaluations.

This does not modify the frozen evaluator, infer MRI weighting from echo time,
select cases by score, or promise segmentation accuracy. Acquisition evidence
must be reviewed independently and bound to the exact image/reference bytes.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

_SHA = re.compile(r"[a-f0-9]{64}")
_METHODS = {"PUBLISHER_CASE_SEQUENCE_REGISTRY", "SOURCE_ACQUISITION_REVIEW"}


def load_sequence_reviews(root: str | Path, documents: Iterable[dict]) -> list[dict]:
    """Check reviewed metadata documents, without opening medical images.

    A hash binds a document; it does not independently prove its clinical truth.
    Short TE/TR, filename guesses and model results are not accepted evidence.
    """
    root = Path(root).resolve()
    records = []
    for document in documents:
        relative = Path(document["path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root):
            raise ValueError("Sequence review must be inside the metadata evidence directory")
        data = path.read_bytes()
        expected = document.get("sha256", "")
        if not _SHA.fullmatch(expected) or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Sequence-review document hash mismatch")
        review = json.loads(data)
        if (review.get("schema") != "MRI_SEQUENCE_REVIEW_V1"
                or review.get("review_status") != "VERIFIED"
                or review.get("verification_method") not in _METHODS
                or not str(review.get("reviewer", "")).strip()
                or not str(review.get("source_record_reference", "")).strip()):
            raise ValueError("Independent acquisition review is missing or not verified")
        for record in review.get("cases", []):
            records.append({**record, "review_document_sha256": expected})
    return records


def assess_t2_inputs(
    manifest: Iterable[dict], dataset: dict, plans: dict, sequence_records: Iterable[dict],
) -> dict[str, Any]:
    """Require the saved single-channel T2 recipe and evidence for every case.

    All requested cases are retained in the assessment. A blocked case blocks
    the entire proposed matched-T2 job; this function never creates a subset.
    Other frozen source/model/runtime/cohort guards remain necessary.
    """
    rows, evidence = list(manifest), list(sequence_records)
    ids = [row.get("case_id") for row in rows]
    if not rows or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Nonempty, unique case identities are required")
    evidence_ids = [r.get("case_id") for r in evidence]
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("Duplicate acquisition evidence must be reconciled")
    if set(evidence_ids) - set(ids):
        raise ValueError("Acquisition evidence contains unexpected cases")
    by_id = {r["case_id"]: r for r in evidence}
    config = plans.get("configurations", {}).get("3d_fullres", {})
    recipe_issues = []
    if dataset.get("channel_names") != {"0": "T2"}:
        recipe_issues.append("EXPECTED_ONE_CHANNEL_0_T2")
    if dataset.get("labels") != {"background": 0, "pancreas": 1}:
        recipe_issues.append("MODEL_LABEL_CONTRACT_CHANGED")
    if config.get("normalization_schemes") != ["ZScoreNormalization"]:
        recipe_issues.append("SAVED_MRI_NORMALIZATION_CHANGED")
    if config.get("use_mask_for_norm") != [False]:
        recipe_issues.append("SAVED_NORMALIZATION_MASK_POLICY_CHANGED")
    if plans.get("image_reader_writer") != "SimpleITKIO":
        recipe_issues.append("SAVED_IMAGE_READER_CHANGED")
    cases = []
    for row in rows:
        reasons = []
        if row.get("modality") != "MRI":
            reasons.append("NOT_MRI")
        if row.get("sequence") != "T2":
            reasons.append("MANIFEST_NOT_VERIFIED_T2")
        if not all(_SHA.fullmatch(row.get(key, "")) for key in ("image_sha256", "reference_sha256")):
            reasons.append("SOURCE_IDENTITIES_MISSING")
        proof = by_id.get(row["case_id"])
        if proof is None:
            reasons.append("NO_BOUND_ACQUISITION_REVIEW")
        else:
            if proof.get("sequence") != "T2" or proof.get("sequence_verified") is not True:
                reasons.append("ACQUISITION_NOT_VERIFIED_T2")
            if not _SHA.fullmatch(proof.get("review_document_sha256", "")):
                reasons.append("REVIEW_DOCUMENT_NOT_HASH_BOUND")
            if any(proof.get(key) != row.get(key) for key in ("image_sha256", "reference_sha256")):
                reasons.append("ACQUISITION_EVIDENCE_SOURCE_MISMATCH")
        cases.append({"case_id": row["case_id"], "sequence_compatible": not reasons, "reasons": reasons})
    passed = not recipe_issues and all(c["sequence_compatible"] for c in cases)
    return {
        "status": "PASS_T2_INPUT_COMPATIBILITY_ONLY" if passed else "BLOCKED_T2_INPUT_COMPATIBILITY",
        "sequence_gate_passed": passed,
        "expected_cases": len(rows),
        "sequence_compatible_cases": sum(c["sequence_compatible"] for c in cases),
        "model_recipe_issues": recipe_issues,
        "cases": cases,
        "accuracy_guaranteed": False,
        "remaining_guards": "Original source/model/runtime/cohort checks and unique run intent remain required",
        "case_subset_created": False,
    }


def review_completed_mri_metrics(rows: Iterable[dict], expected_case_ids: Iterable[str]) -> dict:
    """Flag a complete all-zero cohort for review, retaining every score.

    This is a reporting check after full accounting, not an inference stopping
    rule, an automatic retry, a threshold change or an empty-mask repair.
    """
    rows, expected = list(rows), list(expected_case_ids)
    ids = [r["case_id"] for r in rows]
    if (not expected or len(expected) != len(set(expected))
            or len(ids) != len(set(ids)) or set(ids) != set(expected)):
        raise ValueError("Full exact case accounting is required before cohort quality review")
    scores, empty = [], 0
    for row in rows:
        if row.get("status") != "SCORED":
            raise ValueError("Technical failures/unattempted cases cannot be silently dropped")
        tp, fp, fn = (int(row[k]) for k in ("tp", "fp", "fn"))
        score = float(row["dice"])
        if min(tp, fp, fn) < 0 or tp + fn <= 0 or not math.isfinite(score):
            raise ValueError("Invalid confusion counts, empty reference or nonfinite Dice")
        calculated = 2 * tp / (2 * tp + fp + fn)
        if abs(calculated - score) > 1e-12:
            raise ValueError("Recorded Dice does not match TP/FP/FN")
        scores.append(score)
        empty += tp + fp == 0
    all_zero = all(value == 0 for value in scores)
    return {
        "status": "QUALITY_REVIEW_REQUIRED_ALL_ZERO_DICE" if all_zero else "NO_COHORT_WIDE_ZERO_DICE_ALERT",
        "scored_cases": len(rows), "mean_dice": sum(scores) / len(scores),
        "zero_dice_cases": sum(value == 0 for value in scores), "empty_predictions": empty,
        "scores_or_predictions_changed": False, "automatic_retry": False,
        "no_all_zero_alert_is_not_a_quality_pass": True,
    }
