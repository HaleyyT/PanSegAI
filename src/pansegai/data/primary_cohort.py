"""Build and validate the approved MSD Task07 primary-cohort split candidate.

The functions here are deliberately data-governance utilities: they consume
audited metadata and approved decision records, never raw NIfTI volumes, and
never use model outputs.  A candidate is not a frozen split; an independent
methodology sign-off remains required before it may be renamed or consumed by
formal nnU-Net fingerprinting/planning.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from typing import Any, Iterable

from pansegai.data.duplicate_policy import DUPLICATE_CASE_IDS, validate_duplicate_primary_policy


# ---------------------------------------------------------------------------
# APPROVAL-v1: immutable scientific constants, not performance-tuned choices
# ---------------------------------------------------------------------------
PRIMARY_TARGET_VERSION = "pansegai_pancreas_parenchyma_ct_v1"
PRIMARY_MANIFEST_VERSION = "msd_task07_primary_cohort_v1"
SPLIT_CANDIDATE_VERSION = "msd_task07_ct_split_candidate_v1"
SPLIT_CANDIDATE_STATUS = "PENDING_INDEPENDENT_SIGNOFF"
FROZEN_SPLIT_VERSION = "msd_task07_ct_split_frozen_v1"
FROZEN_SPLIT_STATUS = "FROZEN"
DEFAULT_SEED = 20260826
LOCKED_TEST_FRACTION = 0.20
DEVELOPMENT_FOLDS = 3
QC_PASS_STATES = {"PASS", "PASS_EXPECTED_VARIATION"}

# These are the eight representative reviews selected deterministically by
# ``prepare_audit_next_steps.py`` for the audited MSD Task07 v1 evidence
# package.  The primary-cohort decision relies on this closed ledger, rather
# than treating a missing or empty CSV as implicit approval.  If a future audit
# deliberately selects a different panel, it must create a new versioned
# approval/manifest rather than silently changing this contract.
REQUIRED_QC_REVIEWS = {
    "pancreas_410": "normal_reference_median_foreground",
    "pancreas_261": "smallest_pancreas",
    "pancreas_094": "largest_pancreas",
    "pancreas_360": "highest_anisotropy_and_max_slice_spacing",
    "pancreas_010": "unusual_inplane_spacing",
    "pancreas_409": "minimum_slice_spacing",
    "pancreas_074": "unusual_low_slice_count",
    "pancreas_415": "largest_tumour_burden",
}


def _text(value: Any) -> str:
    return str(value or "").strip()


def _stable(rows: Iterable[dict[str, str]], seed: int, purpose: str) -> list[dict[str, str]]:
    """Return a stable pseudo-random order without global RNG state."""
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(f"{seed}:{purpose}:{row['case_id']}".encode()).hexdigest(),
    )


def _parse_flags(value: str) -> list[str]:
    import json

    try:
        parsed = json.loads(value) if value else []
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON flags: {value!r}") from exc
    if not isinstance(parsed, list):
        raise ValueError("Metadata flags must be a JSON list")
    return [str(item) for item in parsed]


def validate_approval_inputs(policy: dict[str, Any], targets: dict[str, Any]) -> None:
    """Fail closed unless the approved v1 policy and mapping are present."""
    policy_issues = validate_duplicate_primary_policy(policy)
    if policy_issues:
        raise ValueError("Invalid duplicate policy: " + "; ".join(policy_issues))
    if policy.get("status") != "APPROVED" or policy.get("approved_primary_policy") != "EXCLUDE_GROUP_PRIMARY":
        raise ValueError("Primary-cohort generation requires approved EXCLUDE_GROUP_PRIMARY policy.")
    if targets.get("primary_target") != PRIMARY_TARGET_VERSION:
        raise ValueError(f"Primary target must be {PRIMARY_TARGET_VERSION}.")
    target = targets.get("targets", {}).get(PRIMARY_TARGET_VERSION, {})
    if target.get("mapping") != {"0": 0, "1": 1, "2": 0}:
        raise ValueError("Approved primary target must map MSD labels 0→0, 1→1, 2→0.")
    if target.get("status") != "APPROVED_PRIMARY_CT_V1":
        raise ValueError("Primary target has not been recorded as approved.")


def build_primary_eligibility(
    metadata: Iterable[dict[str, str]], qc_rows: Iterable[dict[str, str]],
    policy: dict[str, Any], targets: dict[str, Any],
) -> list[dict[str, str]]:
    """Return all 281 dispositions with exactly 279 primary-eligible cases.

    The approval record retains difficult cases. Therefore every non-duplicate
    case is eligible after the canonical QC ledger is closed; 290/291 are the
    only primary exclusions and remain immutable source/sensitivity evidence.
    """
    validate_approval_inputs(policy, targets)
    source = [dict(row) for row in metadata]
    ids = [row.get("case_id", "") for row in source]
    if len(source) != 281 or len(ids) != len(set(ids)) or not all(ids):
        raise ValueError("Expected 281 unique audited MSD Task07 case records.")
    if not DUPLICATE_CASE_IDS <= set(ids):
        raise ValueError("Audited metadata is missing the approved duplicate pair.")
    qc_source = [dict(row) for row in qc_rows]
    qc_ids = [_text(row.get("case_id")) for row in qc_source]
    if len(qc_ids) != len(set(qc_ids)):
        raise ValueError("QC ledger contains duplicate case IDs.")
    qc_by_case = {case_id: row for case_id, row in zip(qc_ids, qc_source, strict=True)}
    missing_qc = sorted(set(REQUIRED_QC_REVIEWS) - set(qc_by_case))
    if missing_qc:
        raise ValueError("QC ledger is incomplete; missing required reviews for: " + ", ".join(missing_qc))
    for case_id, row in qc_by_case.items():
        if case_id not in ids:
            raise ValueError(f"QC ledger contains unknown case {case_id}.")
        expected_flag = REQUIRED_QC_REVIEWS.get(case_id)
        if expected_flag and _text(row.get("flag_type")) != expected_flag:
            raise ValueError(f"QC case {case_id} has an unexpected review type.")
        if _text(row.get("manual_review_status")) not in QC_PASS_STATES:
            raise ValueError(f"QC case {case_id} is not reconciled to a passing disposition.")
        if not _text(row.get("manual_notes")):
            raise ValueError(f"QC case {case_id} lacks a reconciliation note.")

    result: list[dict[str, str]] = []
    for row in sorted(source, key=lambda item: item["case_id"]):
        case_id = row["case_id"]
        excluded = case_id in DUPLICATE_CASE_IDS
        flags = _parse_flags(row.get("issues", ""))
        if case_id == "pancreas_409":
            flags.append("unusual_topology_small_disconnected_foreground_component")
        if case_id == "pancreas_415":
            flags.append("extreme_tumour_burden_tumour_distorted_anatomy")
        result.append({
            "case_id": case_id,
            "dataset": "MSD_Task07",
            "modality": "CT",
            "included_primary": "false" if excluded else "true",
            "eligibility_status": "EXCLUDED_PRIMARY" if excluded else ("ELIGIBLE_WITH_FLAG" if flags else "ELIGIBLE"),
            "exclusion_reason": "EXACT_IMAGE_DUPLICATE_CONFLICTING_ANNOTATIONS" if excluded else "",
            "duplicate_image_group_id": row.get("duplicate_image_group_id", ""),
            "flags": ";".join(sorted(set(flags))),
            "target_mapping_version": PRIMARY_TARGET_VERSION,
            "image_sha256": row["image_sha256"],
            "mask_sha256": row["mask_sha256"],
            "manifest_version": PRIMARY_MANIFEST_VERSION,
            "decision_reference": "docs/private/PanSegAI_MSD_Primary_Cohort_Target_Split_Approval_v1.md",
        })
    if sum(row["included_primary"] == "true" for row in result) != 279:
        raise RuntimeError("Approved primary cohort must contain exactly 279 cases.")
    return result


def _volume_bin(value: float, lower: float, upper: float) -> str:
    return "small" if value <= lower else "medium" if value <= upper else "large"


def build_split_candidate(
    primary_eligibility: Iterable[dict[str, str]], metadata: Iterable[dict[str, str]], *, seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Allocate the approved 279-case cohort by volume tertile × anisotropy.

    This has no hand placement and no performance inputs.  Hamilton allocation
    preserves each stratum's approximate 20% test share; fold allocation then
    balances stratum counts and total cases across three OOF validation folds.
    """
    eligible_ids = {row["case_id"] for row in primary_eligibility if row.get("included_primary") == "true"}
    if len(eligible_ids) != 279 or DUPLICATE_CASE_IDS & eligible_ids:
        raise ValueError("Candidate split must use exactly the approved 279-case cohort and exclude 290/291.")
    by_id = {row["case_id"]: dict(row) for row in metadata}
    rows = [by_id[case_id] for case_id in sorted(eligible_ids)]
    if any(not _text(row.get("pancreas_volume_cm3")) or not _text(row.get("anisotropy")) for row in rows):
        raise ValueError("Missing primary split covariate; do not impute silently.")
    volumes = sorted(float(row["pancreas_volume_cm3"]) for row in rows)
    lower = volumes[math.ceil(len(rows) / 3) - 1]
    upper = volumes[math.ceil(2 * len(rows) / 3) - 1]
    prepared: list[dict[str, str]] = []
    for row in rows:
        volume = float(row["pancreas_volume_cm3"])
        anisotropy = float(row["anisotropy"])
        volume_category = _volume_bin(volume, lower, upper)
        anisotropy_category = "<=3" if anisotropy <= 3.0 else ">3"
        prepared.append({**row, "stratum": f"{volume_category}|anisotropy_{anisotropy_category}"})
    by_stratum: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in prepared:
        by_stratum[row["stratum"]].append(row)
    target_test = round(len(prepared) * LOCKED_TEST_FRACTION)
    exact = {name: target_test * len(items) / len(prepared) for name, items in by_stratum.items()}
    quota = {name: math.floor(value) for name, value in exact.items()}
    for name in sorted(by_stratum, key=lambda item: (-(exact[item] - quota[item]), item))[:target_test - sum(quota.values())]:
        quota[name] += 1
    test: list[dict[str, str]] = []
    development: list[dict[str, str]] = []
    for name in sorted(by_stratum):
        ordered = _stable(by_stratum[name], seed, "locked-test")
        test.extend(ordered[:quota[name]])
        development.extend(ordered[quota[name]:])
    folds: list[list[dict[str, str]]] = [[] for _ in range(DEVELOPMENT_FOLDS)]
    totals = [0] * DEVELOPMENT_FOLDS
    stratum_totals: dict[str, list[int]] = defaultdict(lambda: [0] * DEVELOPMENT_FOLDS)
    for name in sorted(by_stratum):
        for row in _stable((item for item in development if item["stratum"] == name), seed, "cv-fold"):
            fold = min(range(DEVELOPMENT_FOLDS), key=lambda index: (stratum_totals[name][index], totals[index], index))
            folds[fold].append(row)
            stratum_totals[name][fold] += 1
            totals[fold] += 1
    fold_by_id = {row["case_id"]: index for index, items in enumerate(folds) for row in items}
    test_ids = {row["case_id"] for row in test}
    manifest: list[dict[str, str]] = []
    for row in sorted(prepared, key=lambda item: item["case_id"]):
        # Compare stable identifiers rather than whole dictionaries: future
        # metadata fields must never change a case's role by object equality.
        role = "internal_test" if row["case_id"] in test_ids else "development"
        manifest.append({
            # Every primary-eligible case is its own independent unit because
            # the only exact duplicate group (290/291) is excluded upstream.
            # Export the identifier explicitly: evaluators must not infer
            # grouping from filenames when validating OOF predictions.
            "case_id": row["case_id"], "split_unit_id": f"CASE::{row['case_id']}",
            "dataset": "MSD_Task07", "modality": "CT", "role": role,
            "cv_fold": "" if role == "internal_test" else str(fold_by_id[row["case_id"]]),
            "stratum": row["stratum"], "seed": str(seed), "image_sha256": row["image_sha256"],
            "mask_sha256": row["mask_sha256"], "target_mapping_version": PRIMARY_TARGET_VERSION,
            "duplicate_policy_version": "msd_dup_001_exclude_group_primary_v1",
            "primary_cohort_version": PRIMARY_MANIFEST_VERSION,
            "manifest_version": SPLIT_CANDIDATE_VERSION, "manifest_status": SPLIT_CANDIDATE_STATUS,
        })
    validate_split_candidate(manifest)
    support = {"volume_cutpoints_cm3": {"small_max": lower, "medium_max": upper}, "missing_primary_covariates": 0}
    return manifest, support


def validate_split_candidate(manifest: Iterable[dict[str, str]]) -> None:
    """Assert complete accounting, no role/fold/hash leakage, and approved sizes."""
    rows = [dict(row) for row in manifest]
    ids = [row.get("case_id", "") for row in rows]
    if len(rows) != 279 or len(ids) != len(set(ids)) or DUPLICATE_CASE_IDS & set(ids):
        raise ValueError("Candidate must contain exactly 279 unique non-duplicate case IDs.")
    if any(row.get("dataset") != "MSD_Task07" or row.get("modality") != "CT" for row in rows):
        raise ValueError("Candidate may contain MSD Task07 CT cases only.")
    if any(row.get("split_unit_id") != f"CASE::{row['case_id']}" for row in rows):
        raise ValueError("Candidate must export one explicit split unit per eligible case.")
    if any(row.get("target_mapping_version") != PRIMARY_TARGET_VERSION for row in rows):
        raise ValueError("Candidate target-version mismatch.")
    if any(row.get("manifest_status") != SPLIT_CANDIDATE_STATUS for row in rows):
        raise ValueError("Candidate must remain pending independent sign-off.")
    roles = Counter(row.get("role") for row in rows)
    if roles != Counter({"development": 223, "internal_test": 56}):
        raise ValueError(f"Unexpected approved role counts: {dict(roles)}")
    folds = Counter(row.get("cv_fold") for row in rows if row.get("role") == "development")
    if sorted(folds.values()) != [74, 74, 75] or set(folds) != {"0", "1", "2"}:
        raise ValueError(f"Unexpected approved fold counts: {dict(folds)}")
    if any(row.get("cv_fold") for row in rows if row.get("role") == "internal_test"):
        raise ValueError("Locked-test cases cannot have a CV fold.")
    hash_roles: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        hash_roles[row.get("image_sha256", "")].add((row["role"], row.get("cv_fold", "")))
    if any(not value or len(locations) > 1 for value, locations in hash_roles.items()):
        raise ValueError("Image hash leakage or missing image hash in candidate manifest.")


def validate_frozen_split(manifest: Iterable[dict[str, str]]) -> None:
    """Validate the immutable v1 freeze without weakening candidate checks.

    The final membership, roles, folds, strata and source hashes must be the
    exact already-reviewed candidate.  A freeze changes only the explicit
    lifecycle labels; it must never regenerate or rebalance cases.
    """
    rows = [dict(row) for row in manifest]
    candidate_projection = [
        {
            **row,
            "manifest_version": SPLIT_CANDIDATE_VERSION,
            "manifest_status": SPLIT_CANDIDATE_STATUS,
        }
        for row in rows
    ]
    validate_split_candidate(candidate_projection)
    if any(row.get("manifest_version") != FROZEN_SPLIT_VERSION for row in rows):
        raise ValueError(f"Frozen manifest version must be {FROZEN_SPLIT_VERSION}.")
    if any(row.get("manifest_status") != FROZEN_SPLIT_STATUS for row in rows):
        raise ValueError("Frozen manifest rows must all use manifest_status=FROZEN.")


def subgroup_support(manifest: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Return complete primary-stratum counts for report/Jira evidence."""
    rows = [dict(row) for row in manifest]
    validate_split_candidate(rows)
    strata = sorted({row["stratum"] for row in rows})
    result = []
    for stratum in strata:
        selected = [row for row in rows if row["stratum"] == stratum]
        result.append({
            "stratum": stratum, "overall": str(len(selected)),
            "development": str(sum(row["role"] == "development" for row in selected)),
            "fold_0": str(sum(row.get("cv_fold") == "0" for row in selected)),
            "fold_1": str(sum(row.get("cv_fold") == "1" for row in selected)),
            "fold_2": str(sum(row.get("cv_fold") == "2" for row in selected)),
            "locked_internal_test": str(sum(row["role"] == "internal_test" for row in selected)),
            "interpretation": "EXPLORATORY_DESCRIPTIVE_SUBGROUP",
        })
    return result
