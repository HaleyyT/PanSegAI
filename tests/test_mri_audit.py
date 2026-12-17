from __future__ import annotations

import csv

import nibabel as nib
import numpy as np
import pytest

from scripts.audit_pansegdata_t2 import (
    initialize_or_validate_qc_review,
    initialize_or_validate_reconciliation,
    qc_selection,
)

from pansegai.data.mri_audit import (
    content_digest,
    geometry_comparison,
    included_mapping,
    pair_archive_members,
    released_case_id,
    source_key,
    technical_disposition,
    validate_labels,
)


def test_pair_archive_members_matches_nnunet_image_and_label_names() -> None:
    pairs, diagnostics = pair_archive_members([
        "t2/imagesTr/AHN_0001_0000.nii.gz",
        "t2/labelsTr/AHN_0001.nii.gz",
        "t2/imagesTr/NYU_0001_0000.nii.gz",
        "t2/labelsTr/NYU_0001.nii.gz",
        "__MACOSX/t2/imagesTr/._NYU_0001_0000.nii.gz",
    ])
    assert sorted(pairs) == ["AHN_0001", "NYU_0001"]
    assert diagnostics == {
        "image_count": 2,
        "mask_count": 2,
        "paired_count": 2,
        "missing_masks": [],
        "missing_images": [],
        "duplicate_or_ambiguous_ids": [],
    }


def test_mapping_and_identifiers_preserve_source_provenance() -> None:
    mapping = included_mapping({
        "CAD_03.nii.gz": "MCF_0001_0000.nii.gz",
        "CAD_125.nii.gz": "Not included",
    })
    assert released_case_id("MCF_0001_0000.nii.gz") == "MCF_0001"
    assert mapping["MCF_0001"].source_key == "CAD:3"
    assert source_key("cad_0003.nii.gz") == "CAD:3"


def test_content_digest_is_packaging_independent_but_geometry_sensitive() -> None:
    data = np.arange(8, dtype=np.int16).reshape(2, 2, 2)
    affine = np.eye(4)
    assert content_digest(data.copy(), affine.copy()) == content_digest(data, affine)
    changed = affine.copy(); changed[0, 3] = 1
    assert content_digest(data, affine) != content_digest(data, changed)


def test_label_and_disposition_rules_fail_closed() -> None:
    labels, issues = validate_labels(np.asarray([[[0, 1], [0, 1]]], dtype=np.uint8))
    assert labels == [0, 1]
    assert issues == []
    _, issues = validate_labels(np.asarray([[[0, 2]]], dtype=np.uint8))
    assert "unexpected_label_ids" in issues
    assert "empty_pancreas_foreground" in issues
    assert technical_disposition([], ["high_anisotropy_gt_3"]) == "ELIGIBLE_WITH_FLAG"
    assert technical_disposition(["metadata_unmatched"], []) == "INVESTIGATE"
    assert technical_disposition(["affine_mismatch"], []) == "INVESTIGATE"
    assert technical_disposition(["shape_mismatch"], []) == "INELIGIBLE_PRIMARY"


def test_qc_review_ledger_is_initialized_once_and_never_overwritten(tmp_path) -> None:
    path = tmp_path / "human_qc_review_v1.csv"
    selection = [{
        "case_id": "MCF_0039", "centre": "CAD",
        "selection_reasons": "exact_image_duplicate",
        "figure_path": "figures/MCF_0039.png",
    }]
    initialized = initialize_or_validate_qc_review(path, selection)
    assert initialized[0]["review_status"] == "PENDING"

    with path.open(newline="") as handle:
        reviewed = list(csv.DictReader(handle))
        fields = list(reviewed[0])
    reviewed[0].update({
        "review_status": "COMPLETE", "reviewer": "reviewer",
        "review_date": "2026-09-17", "final_disposition": "ELIGIBLE",
    })
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(reviewed)
    preserved = initialize_or_validate_qc_review(path, selection)
    assert preserved[0]["review_status"] == "COMPLETE"

    with pytest.raises(RuntimeError, match="does not match"):
        initialize_or_validate_qc_review(path, [{**selection[0], "case_id": "OTHER"}])


def test_pristine_qc_ledger_can_follow_a_revised_prespecified_selection(tmp_path) -> None:
    path = tmp_path / "human_qc_review_v1.csv"
    first = [{
        "case_id": "FIRST", "centre": "A", "selection_reasons": "reference",
        "figure_path": "first.png",
    }]
    second = [{
        "case_id": "SECOND", "centre": "B", "selection_reasons": "revised_rule",
        "figure_path": "second.png",
    }]
    initialize_or_validate_qc_review(path, first)
    migrated = initialize_or_validate_qc_review(path, second)
    assert [row["case_id"] for row in migrated] == ["SECOND"]


def test_geometry_comparison_reports_physical_displacement_and_header_codes() -> None:
    data = np.zeros((2, 3, 4), dtype=np.float32)
    image = nib.Nifti1Image(data, np.eye(4))
    shifted = np.eye(4)
    shifted[0, 3] = 1.25
    mask = nib.Nifti1Image(data, shifted)
    comparison = geometry_comparison(image, mask)
    assert comparison["origin_displacement_mm"] == pytest.approx(1.25)
    assert comparison["corner_displacement_max_mm"] == pytest.approx(1.25)
    assert comparison["spacing_max_abs_difference_mm"] == pytest.approx(0.0)
    assert comparison["image_sform_code"] >= 0
    assert comparison["mask_sform_code"] >= 0


def test_qc_selection_includes_anisotropy_outliers_and_low_component_coherence() -> None:
    rows = [{
        "case_id": "CASE_A", "centre": "CENTRE", "technical_disposition": "ELIGIBLE_WITH_FLAG",
        "audit_flags": ["extreme_anisotropy_top_5pct", "largest_component_fraction_lt_0_95"],
        "foreground_volume_ml": 50.0, "anisotropy": 9.0, "slice_count": 30,
        "component_count": 3, "largest_component_fraction": 0.8,
    }]
    selected = qc_selection(rows, seed=1)
    assert "extreme_anisotropy_top_5pct" in selected[0]["selection_reasons"]
    assert "low_largest_component_fraction_lt_0_95" in selected[0]["selection_reasons"]


def test_reconciliation_ledger_captures_independent_decisions(tmp_path) -> None:
    path = tmp_path / "human_qc_reconciliation_v1.csv"
    selection = [{
        "case_id": "DUPLICATE", "centre": "CENTRE",
        "selection_reasons": "exact_image_duplicate_requires_dependency_and_mask_review",
        "figure_path": "duplicate.png",
    }]
    rows = initialize_or_validate_reconciliation(path, selection)
    assert rows[0]["second_review_required"] == "YES"
    assert rows[0]["agreement_status"] == "PENDING"
    assert rows[0]["evidence_links"] == "duplicate.png"
