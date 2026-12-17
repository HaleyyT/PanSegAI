"""EXP-01 guards against claiming an unapproved protocol or split is frozen."""


# ---------------------------------------------------------------------------
# EXP-01: protocol approval gates and scientifically valid role constraints
# ---------------------------------------------------------------------------
def validate_protocol(config: dict) -> list[str]:
    issues = []
    target, split = config.get("primary_target", {}), config.get("split_policy", {})
    external, lock, duplicate = config.get("external_test_dataset", {}), config.get("locked_test_policy", {}), config.get("duplicate_policy", {})
    # A recorded team decision permits candidate generation; only independent
    # sign-off permits the stronger FROZEN claim used by downstream training.
    if config.get("status") == "APPROVED" and not str(target.get("status", "")).startswith("APPROVED"):
        issues.append("APPROVED protocol requires an approved target.")
    if split.get("status") == "FROZEN" and not str(target.get("status", "")).startswith("APPROVED"):
        issues.append("A frozen split requires an approved target.")
    if split.get("unit") != "case" or split.get("slice_level_allowed"): issues.append("Splitting must be case-level only.")
    if external.get("role") == "DEVELOPMENT" or external.get("performance_used_for_development"): issues.append("Locked external performance cannot be used for development.")
    if duplicate.get("required_before_freeze") and split.get("status") == "FROZEN" and not duplicate.get("approved_primary_policy"): issues.append("A frozen split requires a duplicate primary policy.")
    signoff = config.get("independent_methodology_signoff", {})
    if split.get("status") == "FROZEN" and signoff.get("status") != "APPROVED": issues.append("A frozen split requires independent methodology sign-off.")
    if not config.get("evaluation_version"): issues.append("An evaluation version is required.")
    if lock.get("ct_to_mri_claim") == "CENTRE_GENERALISATION": issues.append("CT-to-MRI is a modality shift, not centre generalisation.")
    return issues
