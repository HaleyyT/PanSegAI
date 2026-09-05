"""SCRUM-59 tests for leakage-safe CT cohort role declarations."""

import copy
import json
from pathlib import Path

from pansegai.experiments.ct_roles import validate_ct_experiment_roles


# ---------------------------------------------------------------------------
# SCRUM-59: valid policy plus failures that would contaminate development
# ---------------------------------------------------------------------------
def load_policy() -> dict:
    return json.loads(Path("configs/experiments/ct_experiment_roles_v1.json").read_text())


def test_current_ct_role_policy_is_coherent_but_not_a_split_freeze():
    assert validate_ct_experiment_roles(load_policy()) == []


def test_external_ct_cannot_be_repurposed_for_development():
    policy = load_policy()
    amos = next(row for row in policy["cohorts"] if row["dataset"] == "AMOS")
    amos["prohibited_uses"].remove("model_selection")
    assert any("AMOS external CT role permits a development use" in issue for issue in validate_ct_experiment_roles(policy))


def test_msd_is_the_only_declared_development_cohort_and_mri_is_separate():
    policy = load_policy()
    policy["cohorts"].append(copy.deepcopy(policy["cohorts"][0]))
    issues = validate_ct_experiment_roles(policy)
    assert any("declared exactly once" in issue for issue in issues)

    policy = load_policy()
    policy["out_of_scope_modalities"][0]["role"] = "CONDITIONAL_LOCKED_EXTERNAL_TEST"
    assert any("MRI must be declared" in issue for issue in validate_ct_experiment_roles(policy))


def test_role_document_cannot_claim_to_freeze_the_split():
    policy = load_policy()
    policy["split_status"] = "FROZEN"
    assert any("cannot itself freeze" in issue for issue in validate_ct_experiment_roles(policy))
