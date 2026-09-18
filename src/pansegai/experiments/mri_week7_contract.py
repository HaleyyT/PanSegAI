"""Fail-closed validation for the SCRUM-107/108 MRI handoff contract."""
from __future__ import annotations
from typing import Any, Mapping

BLOCKED = "BLOCKED_PENDING_SEMANTICS_PROVENANCE_AND_REVIEW"

def validate_mri_week7_contract(contract: Mapping[str, Any]) -> list[str]:
    """Return policy violations; an empty list does not grant clinical approval."""
    issues: list[str] = []
    boundary = contract.get("experiment_boundary", {})
    if boundary.get("ct_and_mri_are_separate_experiments") is not True: issues.append("CT and MRI must remain separate experiments.")
    if boundary.get("metrics_may_be_pooled") is not False: issues.append("CT and MRI metrics must not be pooled.")
    if boundary.get("external_data_may_influence_target_split_preprocessing_training_checkpoint_or_redesign") is not False: issues.append("External MRI must not influence development decisions.")
    target = contract.get("target", {})
    if target.get("task") != "binary pancreas-organ segmentation" or target.get("mapping") != {"0": 0, "1": 1}: issues.append("The candidate binary pancreas-organ target/mapping is incomplete.")
    sources = contract.get("candidate_sources", [])
    if not sources or any(source.get("development_allowed_now") is not False for source in sources): issues.append("No MRI source may enter development before formal release.")
    decision = contract.get("role_decision", {})
    if decision.get("status") != "RESOLVED_BY_CONTROLLING_PROTOCOL": issues.append("MRI roles must follow the controlling multicentre protocol.")
    if contract.get("status") != BLOCKED: issues.append("Contract must remain blocked until semantic, provenance and role reviews pass.")
    return issues

def scrum_108_handoff_status(contract: Mapping[str, Any], audit: Mapping[str, Any]) -> dict[str, Any]:
    """Produce an honest handoff—not a derived dataset—while source gates are open."""
    blockers = list(audit.get("formal_training_blockers", []))
    return {"status": "BLOCKED", "formal_dataset_created": False, "allowed_now": "AUDIT_SAFE_FOUR_CASE_TECHNICAL_SMOKE_ONLY", "blocking_gates": blockers, "raw_data_modified": False}
