"""Shared model-independent, patient-level NIfTI segmentation evaluator.

EVAL-01 implementation: canonical case accounting, Dice/HD95-mm evaluation,
provenance capture, and reproducible result artefacts for PanSegAI experiments.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import nibabel as nib
import numpy as np

from .generalisation import dice_per_case, hd95_mm
from .statistics import bootstrap_ci, distribution_summary

FAILURE_STATUSES = {"MISSING_PREDICTION", "MISSING_REFERENCE", "GEOMETRY_MISMATCH", "INVALID_LABEL", "METRIC_ERROR"}


# ---------------------------------------------------------------------------
# EVAL-01: input contracts and safety checks
# ---------------------------------------------------------------------------
def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def load_target_mapping(path: str | Path, name: str) -> dict[int, int]:
    """Load an explicit binary mapping without mutating the source segmentation."""
    targets = load_json(path).get("targets", {})
    if name not in targets: raise ValueError(f"Unknown target mapping: {name}")
    mapping = {int(source): int(target) for source, target in targets[name].items()}
    if set(mapping.values()) - {0, 1}: raise ValueError("EVAL-01 binary evaluator requires target values 0 or 1")
    return mapping


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()


def _case_path(row: dict[str, Any], field: str, directory: Path) -> Path:
    explicit = str(row.get(field, "")).strip()
    return Path(explicit) if explicit else directory / f"{row['case_id']}.nii.gz"


def _map_labels(data: np.ndarray, mapping: dict[int, int], case_id: str, source: str) -> np.ndarray:
    values = np.unique(data)
    if not np.all(np.isfinite(values)) or not np.all(values == values.astype(int)):
        raise ValueError(f"{source} for {case_id} contains non-integer/non-finite segmentation values")
    labels = {int(value) for value in values}
    unexpected = sorted(labels - set(mapping))
    if unexpected: raise ValueError(f"{source} for {case_id} contains labels outside explicit mapping: {unexpected}")
    result = np.zeros(data.shape, dtype=bool)
    for source_label, target_label in mapping.items():
        if target_label: result |= data == source_label
    return result


def _validate_geometry(prediction: nib.Nifti1Image, reference: nib.Nifti1Image, tolerance: float) -> tuple[float, float, float]:
    if prediction.ndim != 3 or reference.ndim != 3: raise ValueError("expected 3D prediction and reference")
    spacing = tuple(float(value) for value in reference.header.get_zooms()[:3])
    if len(spacing) != 3 or not np.all(np.isfinite(spacing)) or not np.all(np.asarray(spacing) > 0):
        raise ValueError("reference has invalid voxel spacing")
    pred_spacing = tuple(float(value) for value in prediction.header.get_zooms()[:3])
    if len(pred_spacing) != 3 or not np.all(np.isfinite(pred_spacing)) or not np.all(np.asarray(pred_spacing) > 0):
        raise ValueError("prediction has invalid voxel spacing")
    if prediction.shape != reference.shape: raise ValueError("shape mismatch")
    if not np.allclose(prediction.affine, reference.affine, rtol=0, atol=tolerance): raise ValueError("affine mismatch")
    return spacing


def _empty_status(prediction: np.ndarray, reference: np.ndarray) -> tuple[str, str, float, float]:
    pred_empty, ref_empty = not prediction.any(), not reference.any()
    if pred_empty and ref_empty: return "SUCCESS", "BOTH_EMPTY", 1.0, 0.0
    if pred_empty: return "EMPTY_PREDICTION", "EMPTY_PREDICTION", 0.0, float("nan")
    if ref_empty: return "EMPTY_REFERENCE", "EMPTY_REFERENCE", 0.0, float("nan")
    return "SUCCESS", "", dice_per_case(prediction, reference), float("nan")


# ---------------------------------------------------------------------------
# EVAL-01: per-case scoring and complete expected-case accounting
# ---------------------------------------------------------------------------
def evaluate_case(row: dict[str, Any], *, predictions_dir: Path, references_dir: Path, mapping: dict[int, int], affine_tolerance: float, provenance: dict[str, str]) -> dict[str, Any]:
    """Evaluate one expected case, returning an accounting row even on failure."""
    result = {"case_id": str(row["case_id"]), "dataset": row.get("dataset", ""), "domain": row.get("domain", ""), "modality": row.get("modality", ""), **provenance,
              "dice": float("nan"), "hd95_mm": float("nan"), "evaluation_status": "METRIC_ERROR", "failure_reason": "", "prediction_hash": "", "reference_hash": ""}
    prediction_path, reference_path = _case_path(row, "prediction_path", predictions_dir), _case_path(row, "ground_truth_path", references_dir)
    if not prediction_path.is_file(): result.update(evaluation_status="MISSING_PREDICTION", failure_reason="MISSING_PREDICTION"); return result
    if not reference_path.is_file(): result.update(evaluation_status="MISSING_REFERENCE", failure_reason="MISSING_REFERENCE"); return result
    try:
        prediction, reference = nib.load(str(prediction_path)), nib.load(str(reference_path))
    except Exception as exc: result.update(evaluation_status="METRIC_ERROR", failure_reason=f"UNREADABLE_NIFTI: {exc}"); return result
    try:
        spacing = _validate_geometry(prediction, reference, affine_tolerance)
    except ValueError as exc: result.update(evaluation_status="GEOMETRY_MISMATCH", failure_reason=str(exc)); return result
    try:
        pred_mask = _map_labels(np.asanyarray(prediction.dataobj), mapping, result["case_id"], "prediction")
        ref_mask = _map_labels(np.asanyarray(reference.dataobj), mapping, result["case_id"], "reference")
    except ValueError as exc: result.update(evaluation_status="INVALID_LABEL", failure_reason=str(exc)); return result
    status, reason, dice, hd95 = _empty_status(pred_mask, ref_mask)
    if status == "SUCCESS" and not reason: hd95 = hd95_mm(pred_mask, ref_mask, spacing)
    result.update(dice=dice, hd95_mm=hd95, evaluation_status=status, failure_reason=reason, prediction_hash=_hash(prediction_path), reference_hash=_hash(reference_path))
    return result


def evaluate_manifest(manifest: Iterable[dict[str, Any]], *, predictions_dir: str | Path, references_dir: str | Path, mapping: dict[int, int], provenance: dict[str, str], affine_tolerance: float = 1e-5) -> list[dict[str, Any]]:
    """Evaluate all expected cases and add explicit rows for extra predictions."""
    rows = [dict(row) for row in manifest]; ids = [str(row.get("case_id", "")) for row in rows]
    if not rows or not all(ids) or len(ids) != len(set(ids)): raise ValueError("Manifest must contain unique, non-empty case IDs")
    prediction_root, reference_root = Path(predictions_dir), Path(references_dir)
    resolved_predictions = [_case_path(row, "prediction_path", prediction_root).resolve() for row in rows if str(row.get("prediction_path", "")).strip()]
    if len(resolved_predictions) != len(set(resolved_predictions)):
        raise ValueError("Manifest maps multiple expected cases to the same prediction file")
    result = [evaluate_case(row, predictions_dir=prediction_root, references_dir=reference_root, mapping=mapping, affine_tolerance=affine_tolerance, provenance=provenance) for row in rows]
    expected = set(ids)
    for path in sorted(prediction_root.glob("*.nii.gz")):
        case_id = path.name.removesuffix(".nii.gz")
        if case_id not in expected:
            result.append({"case_id": case_id, "dataset": "", "domain": "", "modality": "", **provenance, "dice": float("nan"), "hd95_mm": float("nan"), "evaluation_status": "EXTRA_PREDICTION", "failure_reason": "NOT_IN_MANIFEST", "prediction_hash": _hash(path), "reference_hash": ""})
    return sorted(result, key=lambda item: str(item["case_id"]))


def summarise_results(results: Iterable[dict[str, Any]], *, bootstrap_resamples: int = 2000, bootstrap_seed: int = 20260831, confidence_level: float = 0.95) -> dict[str, Any]:
    rows = [dict(row) for row in results]; expected = [row for row in rows if row["evaluation_status"] != "EXTRA_PREDICTION"]
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in expected: groups[(str(row["dataset"]), str(row["domain"]), str(row["modality"]))].append(row)
    def ci(values: list[float]) -> dict[str, Any]: return {"mean": bootstrap_ci(values, "mean", resamples=bootstrap_resamples, seed=bootstrap_seed, confidence_level=confidence_level), "median": bootstrap_ci(values, "median", resamples=bootstrap_resamples, seed=bootstrap_seed, confidence_level=confidence_level)}
    summary = {}
    for key, members in sorted(groups.items()):
        dice, hd95 = [float(row["dice"]) for row in members], [float(row["hd95_mm"]) for row in members]
        summary["|".join(key)] = {"expected_cases": len(members), "successful_dice_cases": int(sum(np.isfinite(dice))), "finite_hd95_cases": int(sum(np.isfinite(hd95))), "failed_cases": int(sum(row["evaluation_status"] in FAILURE_STATUSES for row in members)), "status_counts": dict(Counter(row["evaluation_status"] for row in members)), "reason_counts": dict(Counter(row["failure_reason"] for row in members if row["failure_reason"])), "dice": distribution_summary(dice), "hd95_mm": distribution_summary(hd95), "bootstrap_ci": {"dice": ci(dice), "hd95_mm": ci(hd95)}}
    return {"expected_case_count": len(expected), "extra_prediction_count": len(rows)-len(expected), "groups": summary, "bootstrap": {"resamples": bootstrap_resamples, "seed": bootstrap_seed, "confidence_level": confidence_level}}


# ---------------------------------------------------------------------------
# EVAL-01: canonical outputs, provenance, and audit-metadata linkage
# ---------------------------------------------------------------------------
def write_evaluation_run(results: Iterable[dict[str, Any]], output_dir: str | Path, *, provenance: dict[str, str], bootstrap_resamples: int = 2000, bootstrap_seed: int = 20260831, confidence_level: float = 0.95) -> None:
    """Write canonical result, summary, report, and provenance artifacts."""
    rows = [dict(row) for row in results]; output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    fields = ["case_id", "model_name", "model_version", "dataset", "domain", "modality", "dice", "hd95_mm", "evaluation_status", "failure_reason", "split_version", "target_mapping_version", "evaluation_version", "prediction_run_id", "checkpoint_id", "git_commit", "prediction_hash", "reference_hash"]
    with (output / "per_case_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(rows)
    summary = summarise_results(rows, bootstrap_resamples=bootstrap_resamples, bootstrap_seed=bootstrap_seed, confidence_level=confidence_level)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    manifest = {**provenance, "timestamp_utc": datetime.now(UTC).isoformat(), "metric_definitions": {"dice": "case-level binary Dice", "hd95_mm": "symmetric 95th-percentile surface distance in physical mm"}, "empty_mask_policy": "both_empty=(1.0,0.0); one_empty=(0.0,undefined HD95)", "case_count": summary["expected_case_count"], "software": {"numpy": np.__version__, "nibabel": nib.__version__}}
    (output / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["# PanSegAI evaluation report", "", f"- Model: `{provenance['model_name']}`", f"- Evaluation version: `{provenance['evaluation_version']}`", f"- Target mapping version: `{provenance['target_mapping_version']}`", f"- Expected cases: {summary['expected_case_count']}", f"- Extra predictions: {summary['extra_prediction_count']}", ""]
    for group, values in summary["groups"].items(): lines += [f"## {group}", f"- Dice: mean {values['dice']['mean']}, median {values['dice']['median']}, IQR {values['dice']['iqr']} (n={values['successful_dice_cases']})", f"- HD95 mm: mean {values['hd95_mm']['mean']}, median {values['hd95_mm']['median']}, IQR {values['hd95_mm']['iqr']} (finite n={values['finite_hd95_cases']})", f"- Failed cases: {values['failed_cases']}; reasons: {values['reason_counts']}", ""]
    (output / "evaluation_report.md").write_text("\n".join(lines))


def join_audit_metadata(results_csv: str | Path, audit_csv: str | Path, output_csv: str | Path) -> None:
    """Create a reproducible analysis-ready metrics/audit join keyed by case ID."""
    with Path(audit_csv).open(newline="") as handle: audit = {row["case_id"]: row for row in csv.DictReader(handle)}
    with Path(results_csv).open(newline="") as handle: metrics = list(csv.DictReader(handle))
    if len(audit) == 0 or len({row["case_id"] for row in metrics}) != len(metrics): raise ValueError("audit/results case IDs must be unique")
    fields = list(metrics[0]) + [f"audit_{field}" for field in next(iter(audit.values())) if field != "case_id"]
    with Path(output_csv).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in metrics:
            joined = dict(row); joined.update({f"audit_{key}": value for key, value in audit.get(row["case_id"], {}).items() if key != "case_id"}); writer.writerow(joined)
