"""Validate the CT development/locked-test/external-test information firewall.

SCRUM-61 SUMMARY
================
This module turns the protocol's leakage and external-test restrictions into a
small, testable contract.  It ensures only development data can influence
development decisions, locks duplicate groups together, and requires an
auditable response if locked data is exposed.  It does not inspect images,
generate splits, or grant approval to use any currently locked cohort.
"""
from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# SCRUM-61: decisions that must never be driven by locked or external results
# ---------------------------------------------------------------------------
TUNING_DECISIONS = {
    "preprocessing_design",
    "architecture_selection",
    "augmentation_selection",
    "loss_selection",
    "hyperparameter_selection",
    "checkpoint_selection",
    "case_exclusion",
    "candidate_intervention_selection",
    "debugging",
}
REQUIRED_LEAKAGE_CONTROLS = {
    "slice_level_splitting_allowed": False,
    "duplicate_group_must_remain_together": True,
    "external_cases_allowed_in_development": False,
    "prediction_reference_grid_must_match": True,
    "oof_prediction_must_come_from_held_out_fold": True,
    "source_hashes_required": True,
    "run_registry_required": True,
}
REQUIRED_DEVIATION_FIELDS = {
    "date", "actor", "affected_cases_or_runs", "reason", "approval",
    "locked_data_exposed", "interpretive_impact",
}


def _as_set(section: dict[str, Any], field: str) -> set[str]:
    """Read a list-like policy field defensively; invalid values fail closed."""
    value = section.get(field, [])
    return set(value) if isinstance(value, list) else set()


def validate_leakage_external_test_policy(config: dict[str, Any]) -> list[str]:
    """Return all information-firewall violations in the supplied policy.

    A valid policy is a documented restriction, not evidence that all gates are
    closed.  Training, splitting, target approval, and clinical label review
    continue to be independently governed by their own artifacts.
    """
    issues: list[str] = []
    development = config.get("development_data", {})
    internal = config.get("locked_internal_test", {})
    external = config.get("external_ct_test", {})

    if development.get("permitted_cohort") != "MSD_Task07_CT_development_only":
        issues.append("Only the approved MSD CT development cohort may guide development decisions.")

    # Both locked cohorts need the complete selection/debugging prohibition.
    # Requiring the set rather than one broad sentence makes omissions visible.
    for name, section in (("locked internal test", internal), ("external CT test", external)):
        prohibited = _as_set(section, "prohibited_decisions")
        if not TUNING_DECISIONS.issubset(prohibited):
            issues.append(f"{name.title()} policy does not prohibit every tuning or debugging decision.")
        if "candidate_and_protocol_frozen" not in str(section.get("access_condition", "")):
            issues.append(f"{name.title()} access requires a frozen candidate and protocol.")

    if "development_cv" not in _as_set(external, "prohibited_decisions"):
        issues.append("External CT cases must be explicitly prohibited from development CV.")

    controls = config.get("leakage_controls", {})
    for field, expected in REQUIRED_LEAKAGE_CONTROLS.items():
        if controls.get(field) is not expected:
            issues.append(f"Leakage control {field} must be {expected!r}.")

    deviation = config.get("deviation_policy", {})
    if not REQUIRED_DEVIATION_FIELDS.issubset(_as_set(deviation, "required_fields")):
        issues.append("Deviation records must contain complete locked-data exposure provenance.")
    if "stop tuning" not in str(deviation.get("locked_data_exposure_action", "")).lower():
        issues.append("Locked-data exposure must explicitly stop further tuning.")

    review = config.get("review", {})
    if review.get("required_reviewer_role") != "independent methodology reviewer":
        issues.append("SCRUM-61 requires an independent methodology reviewer.")
    if set(review.get("required_outcomes", [])) != {"PASS", "PASS_WITH_ACTIONS", "BLOCKED"}:
        issues.append("Independent review must record PASS, PASS_WITH_ACTIONS, or BLOCKED.")
    return issues
