"""SCRUM-60 tests for the CT-first, separate-MRI experiment boundary."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from pansegai.experiments.mri_strategy import validate_mri_experiment_strategy


def load_strategy() -> dict:
    return json.loads(Path("configs/experiments/mri_experiment_strategy_v1.json").read_text())


def test_ct_first_mri_strategy_is_explicit_and_not_a_completed_experiment():
    assert validate_mri_experiment_strategy(load_strategy()) == []


def test_mri_cannot_be_pooled_or_used_to_make_ct_generalisation_claims():
    strategy = copy.deepcopy(load_strategy())
    strategy["mri_experiment"]["prohibited_claims"].remove("pooled CT-and-MRI headline performance")
    assert any("claim restrictions" in issue for issue in validate_mri_experiment_strategy(strategy))

    strategy = load_strategy()
    strategy["shared_rules"]["ct_and_mri_may_be_pooled_without_prospective_protocol_amendment"] = True
    assert any("pooling" in issue for issue in validate_mri_experiment_strategy(strategy))


def test_mri_requires_its_own_data_and_methodology_gates():
    strategy = load_strategy()
    strategy["mri_experiment"]["required_gates_before_formal_mri_run"].pop()
    assert any("pre-formal-run gates" in issue for issue in validate_mri_experiment_strategy(strategy))
