"""Regression tests for the SCRUM-107/108 MRI data-control boundary."""
import copy, json
from pathlib import Path
from pansegai.experiments.mri_week7_contract import scrum_108_handoff_status, validate_mri_week7_contract

def contract(): return json.loads(Path("configs/experiments/mri_week7_data_role_contract_v1.json").read_text())
def test_contract_keeps_mri_separate_and_all_sources_out_of_development(): assert validate_mri_week7_contract(contract()) == []
def test_contract_rejects_external_influence():
    value=contract(); value["experiment_boundary"]["external_data_may_influence_target_split_preprocessing_training_checkpoint_or_redesign"]=True
    assert any("External MRI" in issue for issue in validate_mri_week7_contract(value))
def test_handoff_is_blocked_while_audit_gates_are_open():
    handoff=scrum_108_handoff_status(contract(), {"formal_training_blockers":["TARGET_PENDING"]})
    assert handoff["status"] == "BLOCKED" and handoff["blocking_gates"] == ["TARGET_PENDING"]
