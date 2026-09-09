"""Validate the prospective primary-cohort policy for MSD duplicate image content.

SCRUM-96 SUMMARY
================
``pancreas_290`` and ``pancreas_291`` share exactly the same CT image but have
different annotations. Grouping protects partitions from leakage, but cannot
decide whether retaining both, retaining one, or excluding both is the correct
scientific primary-cohort rule. This module makes that decision explicit,
versioned, and fail-closed. It never edits raw cases or chooses a policy for
the team.
"""
from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# SCRUM-96: immutable duplicate evidence and prospective decision contract
# ---------------------------------------------------------------------------
DUPLICATE_GROUP_ID = "MSD_DUP_001"
DUPLICATE_CASE_IDS = {"pancreas_290", "pancreas_291"}
PRIMARY_POLICIES = {"GROUP_BOTH", "KEEP_ONE_PRIMARY", "EXCLUDE_GROUP_PRIMARY"}
APPROVAL_STATES = {"PENDING_TEAM_APPROVAL", "APPROVED", "SUPERSEDED"}


def _text(value: Any) -> str:
    """Read an optional policy value as deterministic, whitespace-free text."""
    return str(value or "").strip()


def validate_duplicate_primary_policy(policy: dict[str, Any]) -> list[str]:
    """Return decision-record violations without inventing a scientific outcome.

    A pending record is valid only when it preserves the evidence and blocks a
    freeze. An approved record needs prospective rationale and reviewer/date
    provenance; ``KEEP_ONE_PRIMARY`` additionally needs source or annotation
    quality evidence, never a convenient post-hoc selection.
    """
    issues: list[str] = []
    state = _text(policy.get("status"))
    if state not in APPROVAL_STATES:
        issues.append("Duplicate policy must use a recognised approval state.")
    if _text(policy.get("duplicate_image_group_id")) != DUPLICATE_GROUP_ID:
        issues.append(f"Duplicate policy must identify {DUPLICATE_GROUP_ID}.")
    if set(policy.get("case_ids", [])) != DUPLICATE_CASE_IDS:
        issues.append("Duplicate policy must account for pancreas_290 and pancreas_291 exactly once each.")
    if _text(policy.get("raw_data_policy")) != "IMMUTABLE":
        issues.append("Duplicate policy must preserve raw images and labels as immutable evidence.")
    if policy.get("partition_invariant") is not True:
        issues.append("Duplicate policy must require the group to remain in one role and CV fold.")
    if not _text(policy.get("evidence_reference")):
        issues.append("Duplicate policy requires a reference to duplicate evidence.")

    approved = _text(policy.get("approved_primary_policy"))
    if state == "PENDING_TEAM_APPROVAL":
        if approved:
            issues.append("A pending duplicate policy cannot name an approved primary policy.")
        return issues
    if state == "APPROVED":
        if approved not in PRIMARY_POLICIES:
            issues.append("An approved duplicate policy must choose GROUP_BOTH, KEEP_ONE_PRIMARY, or EXCLUDE_GROUP_PRIMARY.")
        approval = policy.get("approval", {})
        if not _text(approval.get("date")) or not approval.get("reviewers"):
            issues.append("An approved duplicate policy requires approval date and reviewers.")
        if not _text(policy.get("rationale")):
            issues.append("An approved duplicate policy requires a prospective rationale.")
        sensitivity = policy.get("sensitivity_plan", {})
        if sensitivity.get("status") not in {"PLANNED", "NOT_REQUIRED_WITH_RATIONALE", "COMPLETE"}:
            issues.append("An approved duplicate policy requires a stated sensitivity-plan status.")
        if approved == "KEEP_ONE_PRIMARY":
            selection = policy.get("keep_one_selection", {})
            if _text(selection.get("selected_case")) not in DUPLICATE_CASE_IDS:
                issues.append("KEEP_ONE_PRIMARY requires one selected duplicate case.")
            if not _text(selection.get("source_or_annotation_quality_evidence")):
                issues.append("KEEP_ONE_PRIMARY requires source/annotation-quality evidence; convenience is insufficient.")
    return issues
