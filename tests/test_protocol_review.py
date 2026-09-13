"""SCRUM-62 tests for evidence-based protocol-review outcomes."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from pansegai.experiments.protocol_review import unresolved_gates, validate_protocol_review


# ---------------------------------------------------------------------------
# SCRUM-62: BLOCKED is valid; unsupported PASS is not
# ---------------------------------------------------------------------------
def load_review() -> dict:
    return json.loads(Path("configs/experiments/protocol_review_v1.json").read_text())


def test_current_review_is_a_valid_pass_record():
    review = load_review()
    assert review["review_outcome"] == "PASS"
    assert validate_protocol_review(review) == []
    assert unresolved_gates(review) == []


def test_pass_is_rejected_when_gates_are_still_blocked():
    review = load_review()
    review["gates"]["split_freeze"]["status"] = "BLOCKED"
    assert any("PASS cannot" in issue for issue in validate_protocol_review(review))


def test_every_gate_needs_evidence_and_an_unresolved_action():
    review = copy.deepcopy(load_review())
    review["gates"]["human_qc"]["evidence_reference"] = ""
    review["gates"]["target_mapping"]["status"] = "BLOCKED"
    review["gates"]["target_mapping"]["blocker_or_action"] = ""
    issues = validate_protocol_review(review)
    assert any("human_qc requires an evidence" in issue for issue in issues)
    assert any("target_mapping requires a blocker" in issue for issue in issues)
