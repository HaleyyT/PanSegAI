"""SCRUM-61 tests for the development-versus-confirmatory information firewall."""

import copy
import json
from pathlib import Path

from pansegai.experiments.leakage_policy import validate_leakage_external_test_policy


# ---------------------------------------------------------------------------
# SCRUM-61: reject policy changes that would leak locked/external information
# ---------------------------------------------------------------------------
def load_policy() -> dict:
    return json.loads(Path("configs/experiments/leakage_external_test_policy_v1.json").read_text())


def test_current_leakage_and_external_test_policy_is_internally_coherent():
    assert validate_leakage_external_test_policy(load_policy()) == []


def test_locked_internal_results_cannot_drive_checkpoint_or_debugging():
    policy = load_policy()
    internal = policy["locked_internal_test"]
    internal["prohibited_decisions"].remove("checkpoint_selection")
    assert any("Locked Internal Test policy does not prohibit" in issue for issue in validate_leakage_external_test_policy(policy))


def test_external_cases_cannot_enter_development_or_break_duplicate_grouping():
    policy = load_policy()
    policy["external_ct_test"]["prohibited_decisions"].remove("development_cv")
    policy["leakage_controls"]["duplicate_group_must_remain_together"] = False
    issues = validate_leakage_external_test_policy(policy)
    assert any("External CT cases" in issue for issue in issues)
    assert any("duplicate_group_must_remain_together" in issue for issue in issues)


def test_deviation_response_requires_provenance_and_an_explicit_tuning_stop():
    policy = load_policy()
    policy["deviation_policy"] = copy.deepcopy(policy["deviation_policy"])
    policy["deviation_policy"]["required_fields"].remove("interpretive_impact")
    policy["deviation_policy"]["locked_data_exposure_action"] = "record exposure"
    issues = validate_leakage_external_test_policy(policy)
    assert any("complete locked-data exposure provenance" in issue for issue in issues)
    assert any("stop further tuning" in issue for issue in issues)
