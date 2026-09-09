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
ACQUISITION_METADATA_SCHEMA_VERSION = "acquisition_metadata_v1"

# These values deliberately mirror configs/data/acquisition_metadata_v1.json.
# This role-policy validator uses only cohort-level provenance declarations; the
# full schema is required later for any derived, linked, case-level audit table.
ALLOWED_CENTER_MAPPING_STATUSES = {
    "NOT_REQUIRED",
    "SOURCE_VERIFIED",
    "MAPPED_VERIFIED",
    "UNMAPPED",
    "EXCLUDED_BY_SOURCE_MAPPING",
    "UNKNOWN",
}
ALLOWED_METADATA_LINKAGE_STATUSES = {
    "CASE_LEVEL_VERIFIED",
    "DATASET_LEVEL_ONLY",
    "SOURCE_METADATA_UNJOINED",
    "NOT_AVAILABLE",
}
REQUIRED_COHORT_PROVENANCE_FIELDS = {
    "metadata_linkage_status",
    "source_center_raw",
    "analysis_center",
    "center_mapping_status",
    "center_mapping_version",
    "metadata_source_reference",
    "missingness",
    "case_level_centre_or_scanner_analysis_allowed",
}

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

    # Melika's cross-dataset convention separates provenance evidence from
    # evidence of generalisation.  Requiring its version here prevents a role
    # configuration from silently promoting dataset-level labels to case-level
    # centre/scanner facts.
    if config.get("acquisition_metadata_schema_version") != ACQUISITION_METADATA_SCHEMA_VERSION:
        issues.append(
            "CT role policy must declare acquisition_metadata_v1 provenance semantics."
        )
    if "CASE_LEVEL_VERIFIED" not in str(config.get("provenance_claim_policy", "")):
        issues.append(
            "CT role policy must state that centre/scanner claims require CASE_LEVEL_VERIFIED linkage."
        )

    seen = set()
    for cohort in cohorts:
        key = (cohort.get("dataset"), cohort.get("modality"))
        if not all(key) or key in seen:
            issues.append("Each dataset/modality cohort must be declared exactly once.")
        seen.add(key)
        if cohort.get("modality") != "CT":
            issues.append(f"{cohort.get('dataset', 'unknown')} is not a CT cohort.")

        # A role policy describes a cohort, not individual cases.  It must
        # therefore carry explicit linkage/missingness evidence and cannot
        # authorise centre/scanner analysis without a verified case-level join.
        provenance = cohort.get("provenance")
        if not isinstance(provenance, dict):
            issues.append(f"{cohort.get('dataset', 'unknown')} lacks cohort provenance metadata.")
            continue
        missing_fields = REQUIRED_COHORT_PROVENANCE_FIELDS.difference(provenance)
        if missing_fields:
            issues.append(
                f"{cohort.get('dataset', 'unknown')} provenance lacks required fields: "
                f"{', '.join(sorted(missing_fields))}."
            )
            continue
        if provenance["center_mapping_version"] != ACQUISITION_METADATA_SCHEMA_VERSION:
            issues.append(f"{cohort.get('dataset', 'unknown')} uses an unsupported centre-mapping version.")
        if provenance["center_mapping_status"] not in ALLOWED_CENTER_MAPPING_STATUSES:
            issues.append(f"{cohort.get('dataset', 'unknown')} has an invalid centre-mapping status.")
        linkage_status = provenance["metadata_linkage_status"]
        if linkage_status not in ALLOWED_METADATA_LINKAGE_STATUSES:
            issues.append(f"{cohort.get('dataset', 'unknown')} has an invalid metadata-linkage status.")
            continue
        has_case_level_linkage = linkage_status == "CASE_LEVEL_VERIFIED"
        if provenance["case_level_centre_or_scanner_analysis_allowed"] and not has_case_level_linkage:
            issues.append(
                f"{cohort.get('dataset', 'unknown')} cannot allow centre/scanner analysis without CASE_LEVEL_VERIFIED linkage."
            )
        if "CENTRE_HOLDOUT" in str(cohort.get("claim_scope", "")).upper() and not has_case_level_linkage:
            issues.append(
                f"{cohort.get('dataset', 'unknown')} cannot claim a centre holdout without CASE_LEVEL_VERIFIED linkage."
            )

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
