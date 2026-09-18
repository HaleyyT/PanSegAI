"""Tests for the fail-closed PanSegData T2 review-ledger verifier."""

from scripts.finalize_pansegdata_t2_formal_gates import (
    primary_review_issues,
    reconciliation_issues,
)


def complete_primary(case_id: str = "CASE_001") -> dict[str, str]:
    return {
        "case_id": case_id,
        "review_status": "COMPLETE",
        "reviewer": "Reviewer A",
        "review_date": "2026-09-19",
        "anatomical_coverage": "PASS",
        "image_mask_alignment": "PASS",
        "artifact_or_motion": "CONCERN",
        "annotation_plausibility": "PASS",
        "final_disposition": "ELIGIBLE_WITH_FLAG",
    }


def test_primary_review_requires_all_expected_rows() -> None:
    issues = primary_review_issues([complete_primary()])
    assert any("Expected 83" in issue for issue in issues)


def test_pending_primary_review_is_rejected() -> None:
    rows = [complete_primary(f"CASE_{index:03d}") for index in range(83)]
    rows[7]["review_status"] = "PENDING"
    issues = primary_review_issues(rows)
    assert any("CASE_007" in issue and "not COMPLETE" in issue for issue in issues)


def test_mandatory_second_reviewer_must_be_independent() -> None:
    primary = complete_primary()
    row = {
        "case_id": primary["case_id"],
        "second_review_required": "YES",
        "record_status": "COMPLETE",
        "primary_reviewer": "Reviewer A",
        "primary_review_date": "2026-09-19",
        "primary_disposition": "ELIGIBLE_WITH_FLAG",
        "second_reviewer": "Reviewer A",
        "second_review_date": "2026-09-20",
        "second_disposition": "ELIGIBLE_WITH_FLAG",
        "agreement_status": "AGREE",
        "evidence_links": "overlay.png",
    }
    issues = reconciliation_issues([row] * 83, {primary["case_id"]: primary})
    assert any("must differ" in issue for issue in issues)
