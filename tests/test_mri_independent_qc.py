from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pansegai.data.mri_independent_qc import (
    GeometryPolicy,
    classify,
    decoded_digest,
    dependency_groups,
    geometry_evidence,
    label_evidence,
    morphology_evidence,
    pair_members,
    sha256_path,
    technical_signature,
)


def policy(status: str = "APPROVED") -> GeometryPolicy:
    return GeometryPolicy("test_geometry_v1", status, 1e-4, 0.05, 1e-4, 0.05)


def image(data: np.ndarray, affine: np.ndarray | None = None) -> nib.Nifti1Image:
    return nib.Nifti1Image(data, np.eye(4) if affine is None else affine)


def test_valid_pair_is_resolved() -> None:
    assert classify([], [])[0] == "RESOLVED"


def test_nonblocking_difficulty_rules_are_flags_not_exclusions() -> None:
    for flag in (
        "EXTREME_ANISOTROPY_TOP_5PCT", "FOREGROUND_TOUCHES_IMAGE_BOUNDARY",
        "MULTIPLE_FOREGROUND_COMPONENTS", "SUBSTANTIAL_SECONDARY_COMPONENT",
        "LOW_FOREGROUND_VOLUME_EXTREME", "HIGH_SLICE_COUNT_EXTREME",
    ):
        assert classify([], [flag])[0] == "RESOLVED_WITH_FLAG"


def test_nonfinite_empty_or_invalid_target_is_ineligible() -> None:
    for reason in ("NONFINITE_IMAGE", "NONFINITE_MASK", "EMPTY_FOREGROUND", "INVALID_LABELS",
                   "UNREADABLE_IMAGE", "UNREADABLE_MASK"):
        assert classify([reason], [])[0] == "INELIGIBLE_PRIMARY"


def test_unresolved_patient_identity_is_investigate_for_split_safety() -> None:
    disposition, _, escalation = classify(["PATIENT_ID_UNRESOLVED"], [])
    assert disposition == "INVESTIGATE"
    assert escalation is True


def test_duplicate_conflict_is_investigate() -> None:
    assert classify(["DUPLICATE_CONFLICT_UNRESOLVED"], ["EXACT_IMAGE_DUPLICATE"])[0] == "INVESTIGATE"


def test_geometry_conflict_is_ineligible_but_tiny_approved_difference_is_flaggable() -> None:
    data = np.zeros((4, 4, 4), dtype=np.float32)
    base = image(data)
    tiny_affine = np.eye(4)
    tiny_affine[0, 0] += 1e-5
    tiny = image(data, tiny_affine)
    tiny_evidence = geometry_evidence(base, tiny, policy("APPROVED"))
    assert tiny_evidence["geometry_within_tolerance"] is True
    assert tiny_evidence["geometry_ok"] is True
    assert classify([], ["HEADER_FORM_QUIRK_NONMATERIAL_GEOMETRY"])[0] == "RESOLVED_WITH_FLAG"

    material_affine = np.eye(4)
    material_affine[0, 3] = 2.0
    material = geometry_evidence(base, image(data, material_affine), policy())
    assert material["geometry_within_tolerance"] is False
    assert classify(["MATERIAL_GEOMETRY_FAILURE"], [])[0] == "INELIGIBLE_PRIMARY"


def test_tiny_geometry_difference_waits_for_pending_policy() -> None:
    assert classify(["GEOMETRY_POLICY_NOT_APPROVED"],
                    ["HEADER_FORM_QUIRK_NONMATERIAL_GEOMETRY"])[0] == "INVESTIGATE"


def test_label_checks_cover_nan_empty_and_unexpected_ids() -> None:
    assert label_evidence(np.array([[[0, 1]]], dtype=float))["labels_ok"] is True
    assert label_evidence(np.zeros((2, 2, 2)))["foreground_nonempty"] is False
    assert label_evidence(np.array([[[0, 2]]]))["labels_ok"] is False
    assert label_evidence(np.array([[[0, np.nan]]]))["finite_mask"] is False


def test_morphology_uses_six_connectivity_and_records_boundary() -> None:
    mask = np.zeros((5, 5, 5), dtype=np.uint8)
    mask[0, 1, 1] = 1
    mask[3, 3, 3] = 1
    result = morphology_evidence(mask, voxel_volume_mm3=2.0)
    assert result["component_count"] == 2
    assert result["largest_component_fraction"] == 0.5
    assert result["foreground_touches_boundary"] is True
    assert result["boundary_face_counts"]["x_min"] == 1
    assert result["boundary_foreground_voxel_count"] == 1
    assert len(result["components"]) == 2


def test_exact_duplicate_images_share_dependency_group() -> None:
    rows = [
        {"case_id": "A", "image_content_sha256": "same"},
        {"case_id": "B", "image_content_sha256": "same"},
        {"case_id": "C", "image_content_sha256": "different"},
    ]
    assert dependency_groups(rows) == {"PANSEG_T2_IMAGE_DUP_001": ["A", "B"]}


def test_pairing_requires_exactly_one_image_and_mask() -> None:
    pairs, diagnostics = pair_members([
        "root/imagesTr/A_0000.nii.gz", "root/labelsTr/A.nii.gz",
        "root/imagesTr/B_0000.nii.gz", "root/imagesTr/B_0000.nii",
        "root/labelsTr/B.nii.gz",
    ])
    assert set(pairs) == {"A"}
    assert diagnostics["duplicate_or_ambiguous_ids"] == ["B"]


def test_missing_scanner_metadata_is_unknown_not_exclusion() -> None:
    disposition, _, escalation = classify([], ["ACQUISITION_METADATA_UNKNOWN"])
    assert disposition == "RESOLVED_WITH_FLAG"
    assert escalation is False


def test_raw_file_change_is_detectable(tmp_path: Path) -> None:
    source = tmp_path / "raw.bin"
    source.write_bytes(b"original")
    before = sha256_path(source)
    source.write_bytes(b"changed")
    assert sha256_path(source) != before


def test_decoded_digest_is_deterministic() -> None:
    array = np.arange(8, dtype=np.float32).reshape((2, 2, 2))
    assert decoded_digest(array, np.eye(4)) == decoded_digest(array.copy(), np.eye(4))


def test_technical_signature_ignores_row_order_and_timestamps() -> None:
    rows = [
        {"case_id": "B", "source_image_sha256": "b", "source_mask_sha256": "m2",
         "image_content_sha256": "ib", "mask_content_sha256": "mb", "automated_disposition": "RESOLVED",
         "automated_reason_codes": [], "dependency_group_id": "B", "component_count": 1,
         "largest_component_fraction": 1.0, "foreground_volume_ml": 2.0, "anisotropy_ratio": 1.0,
         "reviewed_at_utc": "first"},
        {"case_id": "A", "source_image_sha256": "a", "source_mask_sha256": "m1",
         "image_content_sha256": "ia", "mask_content_sha256": "ma", "automated_disposition": "RESOLVED",
         "automated_reason_codes": [], "dependency_group_id": "A", "component_count": 1,
         "largest_component_fraction": 1.0, "foreground_volume_ml": 1.0, "anisotropy_ratio": 1.0,
         "reviewed_at_utc": "first"},
    ]
    changed_metadata = [{**row, "reviewed_at_utc": "second"} for row in reversed(rows)]
    assert technical_signature(rows) == technical_signature(changed_metadata)


def test_repository_acceptance_artifacts_cover_382_and_83_when_generated() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "reports/data_audit/pansegdata_t2/independent_review"
    summary_path = output / "independent_qc_summary_v1.json"
    if not summary_path.exists():
        pytest.skip('Original 382-case independent QC evidence is not distributed in the source-only package')
    summary = json.loads(summary_path.read_text())
    assert summary["total_cases_expected"] == 382
    assert summary["total_cases_reviewed"] == 382
    assert summary["missing_cases"] == []
    assert summary["extra_cases"] == []
    assert summary["targeted_qc_cases"] == 83
    assert summary["independent_overlay_count"] == 83
    assert summary["model_outputs_imported_or_required"] is False
    assert summary["raw_data_modified"] is False
    assert summary["unexpected_unexplained_disagreements"] == 0
    with (output / "independent_case_review_v1.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 382
