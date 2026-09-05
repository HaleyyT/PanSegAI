"""Validate the pre-specified roles of CT cohorts before any split is frozen.

SCRUM-59 SUMMARY
================
This module prevents a configuration from quietly treating an external cohort
as development data, treating MRI as CT-domain evidence, or claiming that the
CT split is frozen before its scientific gates are closed.  It validates the
experiment contract only; it does not load images, alter raw data, or generate
any train/validation/test membership.
"""
from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# SCRUM-59: stable CT role vocabulary and non-negotiable leakage boundaries
# ---------------------------------------------------------------------------
DEVELOPMENT_ROLE = "DEVELOPMENT_AND_LOCKED_INTERNAL_TEST"
EXTERNAL_ROLE = "CONDITIONAL_LOCKED_EXTERNAL_TEST"
MRI_ROLE = "SEPARATE_MODALITY_EXPERIMENT"

DEVELOPMENT_ALLOWED = {
    "development_cv",
    "final_locked_internal_evaluation_after_candidate_freeze",
}
EXTERNAL_PROHIBITED = {
    "development_cv",
    "preprocessing_tuning",
    "checkpoint_selection",
    "model_selection",
    "hyperparameter_tuning",
}


def _cohort_by_key(cohorts: list[dict[str, Any]], dataset: str, modality: str) -> dict[str, Any] | None:
    """Find exactly one declared cohort; duplicate declarations are unsafe."""
    matches = [row for row in cohorts if row.get("dataset") == dataset and row.get("modality") == modality]
    return matches[0] if len(matches) == 1 else None


def validate_ct_experiment_roles(config: dict[str, Any]) -> list[str]:
    """Return all role-policy violations without granting scientific approval.

    A zero-length list means the policy is internally coherent.  It does *not*
    mean target semantics, QC, duplicate handling, or a split has been approved.
    Keeping those concepts separate prevents a syntactically valid JSON file
    from being mistaken for permission to train or evaluate on locked cases.
    """
    issues: list[str] = []
    cohorts = config.get("cohorts")
    if not isinstance(cohorts, list) or not cohorts:
        return ["CT role policy requires a non-empty cohort list."]

    seen = set()
    for cohort in cohorts:
        key = (cohort.get("dataset"), cohort.get("modality"))
        if not all(key) or key in seen:
            issues.append("Each dataset/modality cohort must be declared exactly once.")
        seen.add(key)
        if cohort.get("modality") != "CT":
            issues.append(f"{cohort.get('dataset', 'unknown')} is not a CT cohort.")

    msd = _cohort_by_key(cohorts, "MSD_Task07", "CT")
    if not msd or msd.get("role") != DEVELOPMENT_ROLE:
        issues.append("MSD Task07 CT must be the sole development plus locked-internal-test cohort.")
    elif not DEVELOPMENT_ALLOWED.issubset(set(msd.get("allowed_uses", []))):
        issues.append("MSD Task07 CT lacks required development and post-freeze internal-test uses.")

    # External CT cohorts may be audited for eligibility, but their performance
    # may never steer a development choice.  Check the restriction explicitly.
    for cohort in cohorts:
        if cohort.get("role") == EXTERNAL_ROLE:
            prohibited = set(cohort.get("prohibited_uses", []))
            if not EXTERNAL_PROHIBITED.issubset(prohibited):
                issues.append(f"{cohort.get('dataset', 'unknown')} external CT role permits a development use.")
            if not str(cohort.get("approval_status", "")).startswith("CONDITIONAL_PENDING_"):
                issues.append(f"{cohort.get('dataset', 'unknown')} external CT role must remain conditional until audited.")

    if config.get("split_status") == "FROZEN":
        issues.append("SCRUM-59 role policy cannot itself freeze the split; record approval gates in EXP-02.")

    for entry in config.get("out_of_scope_modalities", []):
        if entry.get("modality") == "MRI" and entry.get("role") != MRI_ROLE:
            issues.append("MRI must be declared as a separate modality experiment.")
        if entry.get("modality") == "MRI" and "modality shift" not in entry.get("claim_boundary", "").lower():
            issues.append("MRI claim boundary must state that CT-to-MRI is modality shift.")

    if not config.get("freeze_prerequisites"):
        issues.append("CT role policy must list split-freeze prerequisites.")
    return issues
