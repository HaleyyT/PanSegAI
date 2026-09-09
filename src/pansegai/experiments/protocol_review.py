"""Validate the evidence-linked approval review for the CT experiment protocol.

SCRUM-62 SUMMARY
================
Protocol approval is a scientific review, not a switch that code may turn on.
This module validates a versioned review record and prevents it from declaring
PASS while target, QC, duplicate, external-eligibility, subgroup, split,
evaluation, or run-governance gates remain unresolved. It can validly record a
BLOCKED outcome so the team can progress transparently without mislabelling the
current provisional CT contract as approved.
"""
from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# SCRUM-62: independent protocol-review evidence and approval guard
# ---------------------------------------------------------------------------
REVIEW_OUTCOMES = {"PASS", "PASS_WITH_ACTIONS", "BLOCKED"}
GATE_STATUSES = {"PASS", "PENDING", "BLOCKED", "NOT_APPLICABLE"}
REQUIRED_GATES = {
    "human_qc", "target_mapping", "duplicate_primary_policy",
    "amos_external_eligibility", "subgroup_feasibility", "split_freeze",
    "evaluation_contract", "run_registry",
}


def _text(value: Any) -> str:
    """Return stripped text for JSON-like records without silently accepting None."""
    return str(value or "").strip()


def validate_protocol_review(record: dict[str, Any]) -> list[str]:
    """Return all review-record failures, including unsupported approval claims."""
    issues: list[str] = []
    outcome = _text(record.get("review_outcome"))
    if outcome not in REVIEW_OUTCOMES:
        issues.append("Protocol review must record PASS, PASS_WITH_ACTIONS, or BLOCKED.")
    reviewer = record.get("independent_reviewer", {})
    if not _text(reviewer.get("name")) or not _text(reviewer.get("role")):
        issues.append("Protocol review requires named independent reviewer and role.")
    gates = record.get("gates", {})
    if set(gates) != REQUIRED_GATES:
        issues.append("Protocol review must account for every required approval gate exactly once.")
        return issues
    unresolved: list[str] = []
    for name, gate in gates.items():
        status = _text(gate.get("status"))
        if status not in GATE_STATUSES:
            issues.append(f"Gate {name} has unsupported status {status!r}.")
        if not _text(gate.get("evidence_reference")):
            issues.append(f"Gate {name} requires an evidence reference.")
        if status in {"PENDING", "BLOCKED"}:
            unresolved.append(name)
            if not _text(gate.get("blocker_or_action")):
                issues.append(f"Unresolved gate {name} requires a blocker or next action.")
    if outcome == "PASS" and unresolved:
        issues.append(f"PASS cannot be recorded with unresolved gates: {', '.join(sorted(unresolved))}.")
    if outcome == "BLOCKED" and not unresolved:
        issues.append("BLOCKED requires at least one unresolved gate.")
    if outcome == "PASS_WITH_ACTIONS" and not record.get("post_approval_actions"):
        issues.append("PASS_WITH_ACTIONS requires documented post-approval actions.")
    return issues


def unresolved_gates(record: dict[str, Any]) -> list[str]:
    """Return deterministic unresolved-gate names for a reviewer-facing report."""
    return sorted(
        name for name, gate in record.get("gates", {}).items()
        if _text(gate.get("status")) in {"PENDING", "BLOCKED"}
    )
