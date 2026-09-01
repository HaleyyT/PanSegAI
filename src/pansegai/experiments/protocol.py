"""EXP-01 guards against claiming an unapproved protocol or split is frozen."""


# ---------------------------------------------------------------------------
# EXP-01: protocol approval gates and scientifically valid role constraints
# ---------------------------------------------------------------------------
def validate_protocol(config: dict) -> list[str]:
    issues = []
    target, split = config.get("primary_target", {}), config.get("split_policy", {})
    external, lock, duplicate = config.get("external_test_dataset", {}), config.get("locked_test_policy", {}), config.get("duplicate_policy", {})
    if config.get("status") == "APPROVED" and target.get("status") == "PENDING": issues.append("APPROVED protocol requires a non-pending target.")
    if split.get("status") == "FROZEN" and target.get("status") == "PENDING": issues.append("A frozen split requires an approved target.")
    if split.get("unit") != "case" or split.get("slice_level_allowed"): issues.append("Splitting must be case-level only.")
    if external.get("role") == "DEVELOPMENT" or external.get("performance_used_for_development"): issues.append("Locked external performance cannot be used for development.")
    if duplicate.get("required_before_freeze") and split.get("status") == "FROZEN" and not duplicate.get("approved_primary_policy"): issues.append("A frozen split requires a duplicate primary policy.")
    if not config.get("evaluation_version"): issues.append("An evaluation version is required.")
    if lock.get("ct_to_mri_claim") == "CENTRE_GENERALISATION": issues.append("CT-to-MRI is a modality shift, not centre generalisation.")
    return issues
