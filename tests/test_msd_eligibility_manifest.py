"""Tests for the conservative Task07 pre-freeze eligibility control artifact."""

import pytest

from scripts.generate_msd_eligibility_manifest import build_artifacts


# ---------------------------------------------------------------------------
# DATA-01 PHASE A/G: manifest accounting and no automatic difficulty exclusion
# ---------------------------------------------------------------------------
def metadata_row(case_id: str, *, issues: str = "[]", duplicate_group: str = "") -> dict[str, str]:
    """Minimal audit-shaped row; nonexistent paths test reporting, not raw writes."""
    return {
        "case_id": case_id,
        "duplicate_image_group_id": duplicate_group,
        "image_path": f"/immutable/raw/{case_id}.nii.gz",
        "mask_path": f"/immutable/raw/{case_id}.nii.gz",
        "image_sha256": f"image-{case_id}",
        "mask_sha256": f"mask-{case_id}",
        "image_shape_xyz": "[10, 10, 10]",
        "mask_shape_xyz": "[10, 10, 10]",
        "image_dtype": "float32",
        "mask_dtype": "uint8",
        "spacing_mm_xyz": "[1.0, 1.0, 1.0]",
        "label_ids": "[0, 1, 2]",
        "issues": issues,
    }


def test_manifest_is_complete_deterministic_and_keeps_nonblocking_difficulty():
    metadata = [
        metadata_row("case_b", issues='["extreme_anisotropy"]'),
        metadata_row("case_a"),
        metadata_row("case_duplicate", duplicate_group="MSD_DUP_001"),
    ]
    source, eligibility, summary = build_artifacts(
        metadata, [], dataset_root=None, audit_version="DATA-01", manifest_version="v1"
    )

    assert [row["case_id"] for row in source] == ["case_a", "case_b", "case_duplicate"]
    assert all(row["readability_status"] == "MISSING_ON_DISK" for row in source)
    assert source[0]["image_dtype"] == "float32"
    assert source[0]["mask_dtype"] == "uint8"
    by_case = {row["case_id"]: row for row in eligibility}
    assert by_case["case_a"]["eligibility_status"] == "ELIGIBLE"
    assert by_case["case_b"]["eligibility_status"] == "ELIGIBLE_WITH_FLAG"
    assert by_case["case_duplicate"]["eligibility_status"] == "INVESTIGATE"
    assert by_case["case_duplicate"]["exclusion_reason"] == "APPROVED_DUPLICATE_POLICY_REQUIRED"
    assert {row["included_primary"] for row in eligibility} == {""}
    assert summary["source_case_count"] == summary["eligibility_case_count"] == 3


def test_manifest_routes_pending_human_qc_to_investigation_not_exclusion():
    _, eligibility, _ = build_artifacts(
        [metadata_row("case_qc")],
        [{"case_id": "case_qc", "manual_review_status": "PENDING", "figure_path": "qc.png"}],
        dataset_root=None,
        audit_version="DATA-01",
        manifest_version="v1",
    )

    row = eligibility[0]
    assert row["eligibility_status"] == "INVESTIGATE"
    assert row["automated_integrity_status"] == "HUMAN_QC_PENDING_OR_ESCALATED"
    assert row["review_required"] == "true"
    assert row["included_primary"] == ""


def test_manifest_rejects_duplicate_metadata_and_unknown_qc_case_ids():
    with pytest.raises(ValueError, match="unique, non-empty"):
        build_artifacts(
            [metadata_row("same"), metadata_row("same")], [], dataset_root=None,
            audit_version="DATA-01", manifest_version="v1",
        )
    with pytest.raises(ValueError, match="absent from audit metadata"):
        build_artifacts(
            [metadata_row("known")], [{"case_id": "unknown", "manual_review_status": "PASS"}],
            dataset_root=None, audit_version="DATA-01", manifest_version="v1",
        )
