import numpy as np
import nibabel as nib

from scripts.audit_msd_task07 import (
    flag_duplicate_content, geometry_issues, label_morphology, pair_cases, report, valid_label_ids, volume_cm3,
)
from pansegai.data.splits import (
    assert_no_split_leakage,
    build_provisional_manifest,
    manifest_diagnostics,
    validate_provisional_manifest,
)
from pansegai.evaluation.generalisation import dice_per_case, hd95_mm, performance_deterioration


# ---------------------------------------------------------------------------
# DATA-01 and EXP-02A verification: audit integrity, duplicate grouping,
# morphology fields, physical metrics, and leakage-safe provisional splitting.
# ---------------------------------------------------------------------------
def image(shape=(2, 3, 4), affine=None):
    return nib.Nifti1Image(np.zeros(shape, dtype=np.int16), np.eye(4) if affine is None else affine)


def test_pair_cases_exactly_matches_ids(tmp_path):
    images = [tmp_path / "pancreas_001.nii.gz", tmp_path / "pancreas_002.nii.gz"]
    masks = [tmp_path / "pancreas_002.nii.gz", tmp_path / "pancreas_001.nii.gz"]
    pairs, missing_masks, missing_images, duplicates = pair_cases(images, masks)
    assert [pair[0] for pair in pairs] == ["pancreas_001", "pancreas_002"]
    assert not missing_masks and not missing_images and not duplicates


def test_geometry_detects_shape_and_affine_mismatches():
    assert "shape_mismatch" in geometry_issues(image(), image((3, 3, 4)))
    affine = np.eye(4); affine[0, 3] = 4
    assert "affine_mismatch" in geometry_issues(image(), image(affine=affine))


def test_label_validation_and_physical_volume():
    assert valid_label_ids(np.array([0, 1, 2])) == ([0, 1, 2], [])
    assert valid_label_ids(np.array([0, 3])) == ([0, 3], [3])
    assert volume_cm3(1000, (1.0, 1.0, 1.0)) == 1.0
    assert volume_cm3(10, (2.0, 2.0, 5.0)) == 0.2


def test_label_morphology_is_descriptive_and_uses_default_3d_connectivity():
    mask = np.zeros((5, 5, 5), dtype=np.uint8)
    mask[1:3, 1:3, 1:3] = 1; mask[4, 4, 4] = 1
    result = label_morphology(mask, 1)
    assert result["component_count"] == 2
    assert result["small_components_le_10_voxels"] == 2
    np.testing.assert_allclose(result["largest_component_fraction"], 8 / 9)
    assert result["bbox_dimensions_voxels"] == [4, 4, 4]


def test_duplicate_content_hashes_are_flagged_for_split_leakage_review():
    cases = [{"case_id": "a", "image_sha256": "same", "mask_sha256": "mask-a", "issues": []},
             {"case_id": "b", "image_sha256": "same", "mask_sha256": "mask-b", "issues": []}]
    duplicates = flag_duplicate_content(cases)
    assert duplicates["image"] == {"same": ["a", "b"]}
    assert all("duplicate_image_content_hash" in case["issues"] for case in cases)
    assert {case["duplicate_image_group_id"] for case in cases} == {"MSD_DUP_001"}


def test_report_renders_configurable_label_mapping():
    case = {"issues": [], "anisotropy": 1.0, "slice_count": 4,
            "pancreas_volume_cm3": 2.0, "tumour_volume_cm3": 1.0,
            "foreground_fraction": 0.1}
    text = report({"structure": {"expected_training": 1, "imagesTr": 1,
                   "labelsTr": 1, "expected_test": 0, "imagesTs": 0,
                   "missing_masks": [], "missing_images": [], "duplicates": [],
                   "unreadable": [], "reference": "test"}, "cases": [case]})
    assert "`{0: 0, 1: 1, 2: 1}`" in text


def split_record(case_id, *, duplicate_group="", tumour_voxels="10", anisotropy="2.0", foreground_volume="20.0"):
    return {"case_id": case_id, "dataset": "MSD_Task07", "domain": "MSKCC", "modality": "CT",
            "source_hash": f"image-{case_id}", "mask_hash": f"mask-{case_id}",
            "duplicate_image_group_id": duplicate_group, "tumour_voxels": tumour_voxels,
            "anisotropy": anisotropy, "foreground_volume_cm3": foreground_volume}


def test_provisional_split_is_deterministic_group_aware_and_has_locked_test():
    records = [split_record(f"case_{i}", tumour_voxels="0" if i % 2 else "10", anisotropy="4.0" if i % 3 == 0 else "2.0", foreground_volume=str(i + 1)) for i in range(12)]
    first = build_provisional_manifest(records, seed=7)
    assert first == build_provisional_manifest(records, seed=7)
    assert_no_split_leakage(first)
    assert {row["role"] for row in first} == {"development", "internal_test"}
    assert {row["cv_fold"] for row in first if row["role"] == "development"} == {"0", "1", "2"}
    assert {row["target_mapping_version"] for row in first} == {"UNAPPROVED"}
    assert {row["manifest_status"] for row in first} == {"PROVISIONAL"}


def test_duplicate_image_group_never_crosses_locked_role_or_cv_fold():
    records = [split_record(f"case_{i}", tumour_voxels=str(i % 2), foreground_volume=str(i + 1)) for i in range(10)]
    records.extend([split_record("duplicate_a", duplicate_group="MSD_DUP_001", foreground_volume="11"),
                    split_record("duplicate_b", duplicate_group="MSD_DUP_001", foreground_volume="12")])
    manifest = build_provisional_manifest(records, seed=5)
    duplicate_rows = [row for row in manifest if row["split_unit_id"] == "MSD_DUP_001"]
    assert len(duplicate_rows) == 2
    assert len({row["role"] for row in duplicate_rows}) == 1
    assert len({row["cv_fold"] for row in duplicate_rows}) == 1
    diagnostics = manifest_diagnostics(manifest)
    assert diagnostics["duplicate_image_groups"] == {"MSD_DUP_001": ["duplicate_a", "duplicate_b"]}


def test_split_rejects_duplicate_case_leakage():
    manifest = [dict(build_provisional_manifest([split_record("same"), split_record("other")])[0]),
                dict(build_provisional_manifest([split_record("same"), split_record("other")])[0])]
    with np.testing.assert_raises(ValueError):
        validate_provisional_manifest(manifest)


def test_generalisation_deterioration_respects_metric_direction():
    np.testing.assert_allclose(performance_deterioration(0.90, 0.80, "dice"), 0.10)
    np.testing.assert_allclose(performance_deterioration(4.0, 6.0, "hd95"), 2.0)
    np.testing.assert_allclose(performance_deterioration(0.80, 0.90, "nsd"), -0.10)


def test_dice_and_hd95_are_per_case_and_use_physical_spacing():
    reference = np.zeros((9, 9, 9), dtype=bool); reference[3:6, 3:6, 3:6] = True
    shifted = np.zeros_like(reference); shifted[4:7, 3:6, 3:6] = True
    assert dice_per_case(reference, reference) == 1.0
    np.testing.assert_allclose(hd95_mm(shifted, reference, (2.0, 1.0, 1.0)), 2.0)
