"""Checks of delivered-evidence review, not clinical validation or raw CT QC."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("amos_review", ROOT / "scripts/review_amos_handoff.py")
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)
PACKAGE = ROOT / "docs/private/Ansh/AMOS_Haley_Review_Package_v1"


def test_duplicate_case_ids_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        review.indexed([{"case_id": "a"}, {"case_id": "a"}])


def test_changed_sealed_evidence_rejected(tmp_path):
    evidence = tmp_path / "evidence.txt"
    evidence.write_text("original")
    (tmp_path / "SHA256SUMS.json").write_text(json.dumps({"evidence.txt": review.digest(evidence)}))
    evidence.write_text("changed")
    with pytest.raises(ValueError, match="changed sealed evidence"):
        review.validate(tmp_path)


def test_unsafe_seal_path_rejected(tmp_path):
    (tmp_path / "SHA256SUMS.json").write_text(json.dumps({"../outside": "bad"}))
    with pytest.raises(ValueError, match="unsafe"):
        review.validate(tmp_path)


@pytest.mark.skipif(not PACKAGE.exists(), reason="Private review package is not distributed")
def test_supplied_package_accounting_and_no_approval():
    findings, manifest, checks, pairs = review.validate(PACKAGE)
    assert len(manifest) == 500 and len(checks) == 300 and len(pairs) == 17
    assert findings["sealed_files_verified"] == 60
    assert findings["provisional_retained_scans"] == 262
    assert findings["retained_multiple_components"] == 96
    assert findings["retained_axis2_gap_flags"] == 9
    for field in ("clinical_approval", "human_signoff", "cohort_frozen", "inference_authorised", "remote_raw_volume_checks_rerun"):
        assert findings[field] is False
