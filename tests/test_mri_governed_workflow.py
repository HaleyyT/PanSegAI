"""Approved policy must exclude invalid/unknown/duplicate cases without leakage."""
import json
from pathlib import Path

import pytest

from pansegai.data.mri_governed_workflow import (
    assign_groups, checked_path, read_rows, seal, select_cohort, verify_seal,
)

ROOT = Path(__file__).resolve().parents[1]


def case(name="A_0001", centre="A", content="one", disposition="ELIGIBLE"):
    return {"case_id": name, "centre": centre, "image_content_sha256": content,
            "duplicate_image_group_id": "", "technical_disposition": disposition}


def screen(row, disposition="ELIGIBLE"):
    return {"case_id": row["case_id"], "ai_disposition": disposition, "flags": "[]",
            "dependency_group_id": "UNIT_" + row["case_id"]}


def select(rows, reviews=None):
    return select_cohort(rows, reviews or [screen(r) for r in rows], {"centre_crosswalk": {"A": "Centre A"}})


def test_unknown_centre_quarantined():
    kept, removed = select([case(centre="UNKNOWN", name="UNKNOWN_0001")])
    assert not kept
    assert "UNRESOLVED_CENTRE" in removed[0]["reasons"]


def test_duplicate_content_all_members_excluded():
    kept, removed = select([case(), case(name="A_0002")])
    assert not kept and len(removed) == 2


def test_invalid_pair_excluded_even_if_review_says_keep():
    assert not select([case(disposition="INELIGIBLE")])[0]


def test_invalid_screening_excluded():
    row = case()
    assert not select([row], [screen(row, "INELIGIBLE_PRIMARY")])[0]


def test_keep_difficult_with_flags():
    row = case()
    kept, _ = select([row], [{**screen(row, "ELIGIBLE_WITH_FLAG"), "flags": '["THICK_SLICES"]'}])
    assert kept[0]["screening_flags"] == '["THICK_SLICES"]'


def test_actual_cohort_counts_and_nyu_retention():
    if not (Path(__file__).resolve().parents[1] / 'reports/data_audit/pansegdata_t2/case_audit_v1.csv').exists():
        pytest.skip("Requires a private capstone fixture or operational script")
    base = ROOT / "reports/data_audit/pansegdata_t2"
    audit = read_rows(base / "case_audit_v1.csv")
    screening = read_rows(base / "ai_qc_review_v1/final_decisions/cohort_qc_dispositions_v1.csv")
    identity = json.loads((ROOT / "configs/data/pansegdata_t2_identity_centre_policy_candidate_v1.json").read_text())
    kept, removed = select_cohort(audit, screening, identity)
    assert (len(kept), len(removed)) == (376, 6)
    assert all(r["canonical_centre"] == "New York University" for r in kept
               if r["case_id"] in {"NYU_0064", "NYU_0070", "NYU_0141", "NYU_0153"})
    assigned = assign_groups(kept, 2026, 0.2)
    assert assigned == assign_groups(list(reversed(kept)), 2026, 0.2)
    units = {}
    for row in assigned:
        value = (row["dataset_role"], row["cv_fold"])
        assert units.setdefault(row["dependency_unit"], value) == value
    assert {r["cv_fold"] for r in assigned} == {"0", "1", "2", "LOCKED"}


def test_group_spanning_centres_rejected():
    rows = [{"case_id": str(i), "canonical_centre": str(i), "dependency_unit": "SAME"} for i in range(2)]
    with pytest.raises(ValueError, match="spans centres"):
        assign_groups(rows, 2026, 0.2)


def test_seal_rejects_modified_and_extra_files(tmp_path):
    path = tmp_path / "payload.txt"
    path.write_text("original")
    seal(tmp_path)
    verify_seal(tmp_path)
    path.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_seal(tmp_path)
    path.write_text("original")
    (tmp_path / "extra.txt").write_text("unexpected")
    with pytest.raises(ValueError, match="inventory mismatch"):
        verify_seal(tmp_path)


@pytest.mark.parametrize("relative", ["../escape", "/outside"])
def test_unsafe_package_paths_rejected(tmp_path, relative):
    with pytest.raises(ValueError, match="Unsafe"):
        checked_path(tmp_path, relative)
