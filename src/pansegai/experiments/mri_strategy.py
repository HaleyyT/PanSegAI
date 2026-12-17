"""Validate the frozen CT-first boundary for the future MRI experiment.

SCRUM-60 records a scope decision, not an imaginary completed MRI study.  The
validator prevents a configuration from quietly pooling CT and MRI results or
using MRI evidence to optimise the current CT pathway.
"""
from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# SCRUM-60: a CT-first strategy with a deliberately separate MRI evidence path
# ---------------------------------------------------------------------------
EXPECTED_STATUS = "CT_FIRST_SCOPE_FROZEN_MRI_EXPERIMENT_NOT_STARTED"
MRI_ROLE = "SEPARATE_MODALITY_EXPERIMENT"
REQUIRED_MRI_GATES = {
    "source-supported MRI image-mask inventory and modality/sequence evidence",
    "MRI-specific structural audit and difficult-case QC",
    "target/reference compatibility decision",
    "separate MRI dataset-role and leakage policy",
    "MRI development/locked-evaluation manifest",
    "MRI-specific preprocessing/fingerprint plan based on allowed development data only",
    "evaluation and provenance registration",
}
PROHIBITED_CLAIMS = {
    "CT cross-centre generalisation",
    "CT external-domain generalisation",
    "pooled CT-and-MRI headline performance",
    "MRI-driven CT preprocessing, architecture, checkpoint, or hyperparameter selection",
}


def validate_mri_experiment_strategy(config: dict[str, Any]) -> list[str]:
    """Return all scope-boundary violations without authorising an MRI run.

    A valid configuration means only that CT/MRI claims and dependencies are
    explicit.  It is not evidence that an MRI dataset, target, model, or result
    has been approved.
    """
    issues: list[str] = []
    if config.get("status") != EXPECTED_STATUS:
        issues.append("MRI strategy must remain CT-first with the MRI experiment not started.")

    mri = config.get("mri_experiment")
    if not isinstance(mri, dict):
        return issues + ["MRI strategy requires an mri_experiment record."]
    if mri.get("role") != MRI_ROLE:
        issues.append("MRI must be a separate modality experiment, not a CT cohort.")
    if not REQUIRED_MRI_GATES.issubset(set(mri.get("required_gates_before_formal_mri_run", []))):
        issues.append("MRI strategy lacks one or more required pre-formal-run gates.")
    if not PROHIBITED_CLAIMS.issubset(set(mri.get("prohibited_claims", []))):
        issues.append("MRI strategy lacks one or more required claim restrictions.")
    if "modality-shift" not in str(mri.get("permitted_claim", "")).lower():
        issues.append("MRI strategy must describe CT-to-MRI only as modality shift.")

    shared = config.get("shared_rules")
    if not isinstance(shared, dict) or shared.get("ct_and_mri_may_be_pooled_without_prospective_protocol_amendment") is not False:
        issues.append("CT and MRI pooling must require a prospective protocol amendment.")
    if isinstance(shared, dict) and shared.get("locked_or_external_results_may_select_model_choices") is not False:
        issues.append("MRI strategy must prohibit locked/external-result-driven model selection.")
    return issues
