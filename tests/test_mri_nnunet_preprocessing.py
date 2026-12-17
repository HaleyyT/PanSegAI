from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

from pansegai.data.mri_nnunet_preprocessing import (
    FORMAL_MODE,
    SMOKE_MODE,
    FORMAL_READINESS_STATUS,
    MRIReadinessError,
    REQUIRED_FORMAL_GATES,
    build_nnunet_derivative,
    build_readiness_record,
    discover_smoke_manifest,
    load_frozen_manifest,
    required_manifest_fields,
    load_target_mapping,
    validate_readiness,
    write_target_mask,
)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32])
def test_identity_mask_recompression_preserves_canonical_content(tmp_path, dtype):
    from pansegai.data.mri_audit import content_digest
    data = np.zeros((6, 7, 8), dtype=dtype)
    data[2:4, 2:5, 2:6] = 1
    affine = np.diag([0.8, 0.8, 3.0, 1.0])
    source = tmp_path / "mask.nii"
    output = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), source)
    write_target_mask(source, output, {0: 0, 1: 1})
    before, after = nib.load(source), nib.load(output)
    assert before.get_data_dtype() == after.get_data_dtype()
    assert content_digest(np.asanyarray(before.dataobj), before.affine) == content_digest(
        np.asanyarray(after.dataobj), after.affine)


def _write_pair(images: Path, labels: Path, case_id: str, value: float = 1.0) -> None:
    """Create a small but valid 3-D MRI/mask pair for integration testing."""
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    image = np.full((6, 7, 8), value, dtype=np.float32)
    image[2:5, 2:5, 2:6] += 2.0  # Non-constant source image is required.
    mask = np.zeros((6, 7, 8), dtype=np.uint8)
    mask[2:5, 2:5, 2:6] = 1
    affine = np.diag([0.8, 0.8, 3.0, 1.0])
    nib.save(nib.Nifti1Image(image, affine), images / f"{case_id}_0000.nii.gz")
    nib.save(nib.Nifti1Image(mask, affine), labels / f"{case_id}.nii.gz")


def _smoke_target(path: Path) -> Path:
    path.write_text(json.dumps({
        "target_version": "pansegai_mri_pancreas_organ_t2_candidate_v1",
        "status": "PENDING_AUTHORITATIVE_CONFIRMATION",
        "mapping": {"0": 0, "1": 1},
    }))
    return path


def _formal_target(path: Path) -> Path:
    path.write_text(json.dumps({
        "target_version": "pansegai_mri_pancreas_organ_t2_v1",
        "status": "FROZEN",
        "mapping": {"0": 0, "1": 1},
    }))
    return path


def test_current_audit_readiness_fails_closed() -> None:
    readiness = build_readiness_record(
        {
            "audit_version": "audit-v1",
            "formal_training_blockers": ["TARGET_SEMANTICS_NOT_AUTHORITATIVELY_FROZEN"],
            "target": {"candidate_version": "candidate", "status": "PENDING"},
            "patient_grouping": {"status": "UNVERIFIED"},
            "human_qc": {"status": "PENDING"},
            "second_review_and_reconciliation": {"status": "PENDING"},
            "licensing": {"status": "CONFLICT"},
        },
        {"status": "BLOCKED"},
    )
    assert readiness["status"] == "BLOCKED"
    assert "TARGET_SEMANTICS_FROZEN" in readiness["blocking_gates"]
    with pytest.raises(MRIReadinessError, match="Formal MRI derived-data generation is blocked"):
        validate_readiness(readiness, FORMAL_MODE)


def test_smoke_builds_exactly_four_cases_with_nn_unet_layout(tmp_path: Path) -> None:
    images, labels = tmp_path / "raw" / "imagesTr", tmp_path / "raw" / "labelsTr"
    case_ids = [f"T2_{index:04d}" for index in range(1, 5)]
    for index, case_id in enumerate(case_ids):
        _write_pair(images, labels, case_id, value=float(index + 1))
    audit_csv = tmp_path / "smoke_audit.csv"
    with audit_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "technical_disposition", "review_status", "duplicate_group_id", "dataset_role"])
        writer.writeheader()
        for case_id in case_ids:
            writer.writerow({"case_id": case_id, "technical_disposition": "ELIGIBLE", "review_status": "RESOLVED", "duplicate_group_id": "NONE", "dataset_role": "DEVELOPMENT"})
    target = load_target_mapping(_smoke_target(tmp_path / "target.json"), SMOKE_MODE)
    rows = discover_smoke_manifest(images, labels, case_ids, target["target_version"])
    verification = build_nnunet_derivative(
        rows, target, tmp_path / "derived", dataset_id=901, mode=SMOKE_MODE, project_root=tmp_path,
    )
    dataset = tmp_path / "derived" / "Dataset901_PanSegAIMRIT2"
    assert verification["expected_case_count"] == 4
    assert verification["actual_image_case_count"] == 4
    assert verification["evidence_labels"] == ["MRI_MVP_EXPLORATORY", "DEVELOPMENT_ONLY", "NOT_FORMAL_EVIDENCE"]
    assert {path.name for path in (dataset / "imagesTr").glob("*.nii.gz")} == {f"{case}_0000.nii.gz" for case in case_ids}
    assert {path.name for path in (dataset / "labelsTr").glob("*.nii.gz")} == {f"{case}.nii.gz" for case in case_ids}
    metadata = json.loads((dataset / "dataset.json").read_text())
    assert metadata["channel_names"] == {"0": "T2"}
    assert metadata["labels"] == {"background": 0, "pancreas": 1}
    with (dataset / "derived_dataset_manifest.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4


def test_smoke_cli_runs_end_to_end_for_four_cases(tmp_path: Path) -> None:
    """Exercise the same launcher a Kaggle notebook invokes, not only helpers."""
    images, labels = tmp_path / "raw" / "imagesTr", tmp_path / "raw" / "labelsTr"
    case_ids = [f"T2_{index:04d}" for index in range(1, 5)]
    for index, case_id in enumerate(case_ids):
        _write_pair(images, labels, case_id, value=float(index + 1))
    audit_csv = tmp_path / "smoke_audit.csv"
    with audit_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "technical_disposition", "review_status", "duplicate_group_id", "dataset_role"])
        writer.writeheader()
        for case_id in case_ids:
            writer.writerow({"case_id": case_id, "technical_disposition": "ELIGIBLE", "review_status": "RESOLVED", "duplicate_group_id": "NONE", "dataset_role": "DEVELOPMENT"})
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = f"{repository / 'src'}:{repository}"
    command = [
        sys.executable, "scripts/prepare_pansegdata_t2_nnunet.py", "build",
        "--mode", "SMOKE", "--target-config", str(_smoke_target(tmp_path / "target.json")),
            "--images-dir", str(images), "--labels-dir", str(labels), "--smoke-audit-case-csv", str(audit_csv),
        "--dataset-id", "901", "--output-root", str(tmp_path / "output"),
    ] + [argument for case_id in case_ids for argument in ("--case-id", case_id)]
    result = subprocess.run(command, cwd=repository, text=True, capture_output=True, env=environment, check=False)
    assert result.returncode == 0, result.stderr
    verification = json.loads(result.stdout)
    assert verification["expected_case_count"] == 4
    assert verification["actual_image_case_count"] == 4


def test_source_hash_change_stops_smoke_build(tmp_path: Path) -> None:
    images, labels = tmp_path / "raw" / "imagesTr", tmp_path / "raw" / "labelsTr"
    _write_pair(images, labels, "T2_0001")
    target = load_target_mapping(_smoke_target(tmp_path / "target.json"), SMOKE_MODE)
    rows = discover_smoke_manifest(images, labels, ["T2_0001"], target["target_version"])
    with (images / "T2_0001_0000.nii.gz").open("ab") as handle:
        handle.write(b"changed-after-manifest")
    with pytest.raises(MRIReadinessError, match="RAW_SOURCE_HASH_CHANGED"):
        build_nnunet_derivative(rows, target, tmp_path / "derived", dataset_id=901, mode=SMOKE_MODE)
    assert not (tmp_path / "derived").exists()


def test_formal_manifest_rejects_locked_case_before_file_copy(tmp_path: Path) -> None:
    manifest = tmp_path / "frozen.csv"
    fields = [
        "derived_case_id", "source_case_id", "patient_or_group_id", "dataset_role", "cv_fold",
        "source_image_path", "source_mask_path", "source_image_sha256", "source_mask_sha256",
        "technical_disposition", "manifest_status", "target_version", "split_manifest_version",
        "duplicate_policy_version", "geometry_policy_version",
    ]
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        writer.writerow({field: "x" for field in fields} | {
            "derived_case_id": "T2_0001", "dataset_role": "LOCKED_INTERNAL", "cv_fold": "NOT_APPLICABLE",
            "technical_disposition": "ELIGIBLE", "manifest_status": "FROZEN",
            "target_version": "pansegai_mri_pancreas_organ_t2_v1",
        })
    with pytest.raises(MRIReadinessError, match="missing fields"):
        load_frozen_manifest(manifest, "pansegai_mri_pancreas_organ_t2_v1")


def test_formal_requires_every_gate_even_if_status_is_ready() -> None:
    readiness = {"status": FORMAL_READINESS_STATUS, "gate_statuses": {gate: "PASS" for gate in REQUIRED_FORMAL_GATES}}
    readiness["gate_statuses"]["HUMAN_QC_COMPLETE"] = "BLOCKED"
    with pytest.raises(MRIReadinessError, match="HUMAN_QC_COMPLETE"):
        validate_readiness(readiness, FORMAL_MODE)


def test_output_inside_raw_source_tree_is_rejected(tmp_path: Path) -> None:
    images, labels = tmp_path / "data" / "raw" / "imagesTr", tmp_path / "data" / "raw" / "labelsTr"
    _write_pair(images, labels, "T2_0001")
    target = load_target_mapping(_smoke_target(tmp_path / "target.json"), SMOKE_MODE)
    rows = discover_smoke_manifest(images, labels, ["T2_0001"], target["target_version"])
    with pytest.raises(MRIReadinessError, match="immutable data/raw"):
        build_nnunet_derivative(rows, target, tmp_path / "data" / "raw" / "derived", 901, SMOKE_MODE, tmp_path)


def _full_manifest_row(tmp_path: Path, case_id: str, role: str, fold: str, *, patient: str | None = None,
                       disposition: str = "ELIGIBLE", review: str = "RESOLVED") -> dict[str, str]:
    """Make a complete, byte-identifiable formal-manifest test row."""
    images, labels = tmp_path / "source" / "imagesTr", tmp_path / "source" / "labelsTr"
    _write_pair(images, labels, case_id)
    return {field: "value" for field in required_manifest_fields()} | {
        "derived_case_id": case_id, "source_case_id": case_id, "patient_id": patient or f"P_{case_id}",
        "dependency_group_id": patient or f"D_{case_id}", "duplicate_group_id": "NONE", "split_unit_id": patient or f"S_{case_id}",
        "dataset_role": role, "cv_fold": fold, "source_image_path": str(images / f"{case_id}_0000.nii.gz"),
        "source_mask_path": str(labels / f"{case_id}.nii.gz"), "source_image_sha256": __import__("hashlib").sha256((images / f"{case_id}_0000.nii.gz").read_bytes()).hexdigest(),
        "source_mask_sha256": __import__("hashlib").sha256((labels / f"{case_id}.nii.gz").read_bytes()).hexdigest(),
        "technical_disposition": disposition, "review_status": review, "manifest_status": "FROZEN",
        "target_version": "pansegai_mri_pancreas_organ_t2_v1", "split_manifest_version": "split_v1",
        "duplicate_policy_version": "dup_v1", "geometry_policy_version": "geometry_v1", "source_dataset_version": "source_v1",
        "code_version": "code_v1", "provenance_evidence_path": "reports/provenance.md",
        "geometry_review_status": "APPROVED", "geometry_review_evidence": "reports/geometry.md",
    }


def _write_full_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=required_manifest_fields()); writer.writeheader(); writer.writerows(rows)


def test_full_manifest_returns_only_development_after_validating_locked_rows(tmp_path: Path) -> None:
    rows = [_full_manifest_row(tmp_path, "T2_0001", "DEVELOPMENT", "0"), _full_manifest_row(tmp_path, "T2_0002", "DEVELOPMENT", "1"), _full_manifest_row(tmp_path, "T2_0003", "DEVELOPMENT", "2"), _full_manifest_row(tmp_path, "T2_0004", "LOCKED_INTERNAL", "LOCKED")]
    manifest = tmp_path / "full.csv"; _write_full_manifest(manifest, rows)
    development = load_frozen_manifest(manifest, "pansegai_mri_pancreas_organ_t2_v1", "geometry_v1")
    assert [row["derived_case_id"] for row in development] == ["T2_0001", "T2_0002", "T2_0003"]


def test_full_manifest_rejects_cross_role_patient_before_filtering(tmp_path: Path) -> None:
    rows = [_full_manifest_row(tmp_path, "T2_0001", "DEVELOPMENT", "0", patient="same"), _full_manifest_row(tmp_path, "T2_0002", "DEVELOPMENT", "1"), _full_manifest_row(tmp_path, "T2_0003", "DEVELOPMENT", "2"), _full_manifest_row(tmp_path, "T2_0004", "LOCKED_INTERNAL", "LOCKED", patient="same")]
    manifest = tmp_path / "full.csv"; _write_full_manifest(manifest, rows)
    with pytest.raises(MRIReadinessError, match="crosses roles"):
        load_frozen_manifest(manifest, "pansegai_mri_pancreas_organ_t2_v1")


def test_eligible_with_flag_requires_resolved_review(tmp_path: Path) -> None:
    rows = [_full_manifest_row(tmp_path, "T2_0001", "DEVELOPMENT", "0", disposition="ELIGIBLE_WITH_FLAG", review="INVESTIGATE"), _full_manifest_row(tmp_path, "T2_0002", "DEVELOPMENT", "1"), _full_manifest_row(tmp_path, "T2_0003", "DEVELOPMENT", "2"), _full_manifest_row(tmp_path, "T2_0004", "LOCKED_INTERNAL", "LOCKED")]
    manifest = tmp_path / "full.csv"; _write_full_manifest(manifest, rows)
    with pytest.raises(MRIReadinessError, match="Unresolved"):
        load_frozen_manifest(manifest, "pansegai_mri_pancreas_organ_t2_v1")


def test_smoke_audit_rejects_duplicate_or_investigate_case(tmp_path: Path) -> None:
    images, labels = tmp_path / "raw/imagesTr", tmp_path / "raw/labelsTr"; _write_pair(images, labels, "T2_0001")
    with pytest.raises(MRIReadinessError, match="not audit-safe"):
        discover_smoke_manifest(images, labels, ["T2_0001"], "candidate", [{"case_id": "T2_0001", "technical_disposition": "ELIGIBLE", "review_status": "INVESTIGATE", "duplicate_group_id": "NONE"}])


def test_readiness_requires_positive_evidence_not_missing_blocker_words() -> None:
    readiness = build_readiness_record({"audit_version": "v1", "target": {"status": "FROZEN"}, "patient_grouping": {"status": "VERIFIED"}, "human_qc": {"status": "COMPLETE"}, "licensing": {"status": "DOCUMENTED"}}, {"manifest_version": "v1"})
    assert readiness["status"] == "BLOCKED"
    assert readiness["gate_statuses"]["DUPLICATE_POLICY_FROZEN"]["status"] == "BLOCKED"
