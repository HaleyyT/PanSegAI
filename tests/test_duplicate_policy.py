"""SCRUM-96 tests for prospective duplicate-policy governance."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from pansegai.data.duplicate_policy import validate_duplicate_primary_policy


# ---------------------------------------------------------------------------
# SCRUM-96: protect raw evidence and reject an arbitrary approval
# ---------------------------------------------------------------------------
def load_policy() -> dict:
    return json.loads(Path("configs/data/msd_duplicate_primary_policy_v1.json").read_text())


def test_pending_policy_is_valid_but_does_not_choose_a_primary_rule():
    policy = load_policy()
    assert policy["status"] == "PENDING_TEAM_APPROVAL"
    assert policy["approved_primary_policy"] is None
    assert validate_duplicate_primary_policy(policy) == []


def test_pending_policy_cannot_claim_an_approval_and_must_preserve_grouping():
    policy = load_policy()
    policy["approved_primary_policy"] = "GROUP_BOTH"
    policy["partition_invariant"] = False
    issues = validate_duplicate_primary_policy(policy)
    assert any("pending" in issue.lower() for issue in issues)
    assert any("one role and CV fold" in issue for issue in issues)


def test_keep_one_requires_non_arbitrary_source_or_annotation_evidence():
    policy = load_policy()
    policy.update({
        "status": "APPROVED", "approved_primary_policy": "KEEP_ONE_PRIMARY",
        "rationale": "Use a canonical annotation only when source evidence supports it.",
        "approval": {"date": "2026-09-06", "reviewers": ["Haley", "Vickie"]},
        "sensitivity_plan": {"status": "PLANNED"},
        "keep_one_selection": {"selected_case": "pancreas_290", "source_or_annotation_quality_evidence": "source evidence reference"},
    })
    assert validate_duplicate_primary_policy(policy) == []
    unsupported = copy.deepcopy(policy)
    unsupported["keep_one_selection"]["source_or_annotation_quality_evidence"] = ""
    assert any("quality evidence" in issue for issue in validate_duplicate_primary_policy(unsupported))


def test_policy_must_match_the_exact_duplicate_evidence():
    policy = load_policy()
    policy["case_ids"] = ["pancreas_290"]
    assert any("290 and pancreas_291" in issue for issue in validate_duplicate_primary_policy(policy))
