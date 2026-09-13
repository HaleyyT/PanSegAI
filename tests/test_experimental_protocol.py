import json
from pathlib import Path
from pansegai.experiments.protocol import validate_protocol


# ---------------------------------------------------------------------------
# EXP-01 verification: protocol approval and external-evaluation safeguards
# ---------------------------------------------------------------------------
def load(): return json.loads(Path("configs/experiments/experimental_protocol_v1.json").read_text())
def test_approved_candidate_config_is_coherent(): assert validate_protocol(load()) == []
def test_frozen_requires_target_and_duplicate_policy():
    c = load(); c["split_policy"]["status"] = "FROZEN"; c["primary_target"]["status"] = "PENDING"; c["duplicate_policy"]["approved_primary_policy"] = None; c["independent_methodology_signoff"]["status"] = "PENDING"; issues = validate_protocol(c)
    assert any("approved target" in x for x in issues) and any("duplicate primary policy" in x for x in issues)
    assert any("independent methodology sign-off" in x for x in issues)
def test_external_development_and_ct_mri_claim_rejected():
    c = load(); c["external_test_dataset"]["performance_used_for_development"] = True; c["locked_test_policy"]["ct_to_mri_claim"] = "CENTRE_GENERALISATION"
    assert len(validate_protocol(c)) == 2
