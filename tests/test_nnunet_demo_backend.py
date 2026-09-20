from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from pansegai.inference import backends
from pansegai.inference.backends import BackendResult, NiftiImage, NnUNetBackend
from pansegai.inference.demo import deterministic_demo_slices, run_demo
from pansegai.inference.model_bundle import (
    TARGET_MAPPING,
    TARGET_VERSION,
    load_and_validate_model_bundle,
    resolve_oof_case,
    sha256_file,
)


def _artifact(path: Path, root: Path) -> dict[str, str]:
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}


def make_bundle(tmp_path: Path, *, manifest_status: str = "PENDING_INDEPENDENT_SIGNOFF") -> Path:
    root = tmp_path / "bundle"
    root.mkdir(parents=True)
    dataset_name, trainer, plans, configuration = "Dataset777_Test", "nnUNetTrainer", "nnUNetPlans", "3d_fullres"
    results = root / "nnUNet_results"
    training = results / dataset_name / f"{trainer}__{plans}__{configuration}"
    folds: dict[str, dict[str, str]] = {}
    for fold in range(3):
        checkpoint = training / f"fold_{fold}" / "checkpoint_final.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(f"fold-{fold}".encode())
        folds[str(fold)] = _artifact(checkpoint, root)

    development = [f"case_{index:03d}" for index in range(223)]
    internal = [f"locked_{index:03d}" for index in range(56)]
    manifest = root / "manifest.csv"
    fields = ["case_id", "split_unit_id", "role", "cv_fold", "target_mapping_version", "manifest_status", "image_sha256"]
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, case_id in enumerate(development):
            writer.writerow({
                "case_id": case_id, "split_unit_id": f"CASE::{case_id}", "role": "development",
                "cv_fold": str(index % 3), "target_mapping_version": TARGET_VERSION,
                "manifest_status": manifest_status, "image_sha256": "1" * 64,
            })
        for case_id in internal:
            writer.writerow({
                "case_id": case_id, "split_unit_id": f"CASE::{case_id}", "role": "internal_test",
                "cv_fold": "", "target_mapping_version": TARGET_VERSION,
                "manifest_status": manifest_status, "image_sha256": "2" * 64,
            })
    split_payload = []
    for fold in range(3):
        validation = [case_id for index, case_id in enumerate(development) if index % 3 == fold]
        split_payload.append({"train": sorted(set(development) - set(validation)), "val": validation})
    splits = root / "splits_final.json"
    splits.write_text(json.dumps(split_payload))
    dataset_json = training / "dataset.json"
    dataset_json.write_text(json.dumps({"channel_names": {"0": "CT"}, "labels": {"background": 0, "pancreas": 1}}))
    plans_json = training / "plans.json"; plans_json.write_text("{}")
    provenance = root / "derived_provenance.json"; provenance.write_text("{}")
    label_hashes = root / "derived_label_hashes.json"
    label_hashes.write_text(json.dumps({
        "case_count": 223, "labels": [0, 1],
        "per_case_sha256": {case_id: "0" * 64 for case_id in development},
    }))
    image_hashes = root / "derived_image_hashes.json"
    image_hashes.write_text(json.dumps({
        "case_count": 223,
        "per_case_sha256": {case_id: "3" * 64 for case_id in development},
    }))
    bundle = root / "model_bundle.json"
    bundle.write_text(json.dumps({
        "schema_version": 1,
        "run_id": "RUN_TEST",
        "git_commit": "test-commit",
        "environment": "test-environment",
        "nnunet_version": "2.6.2",
        "dataset_name": dataset_name,
        "configuration": configuration,
        "trainer": trainer,
        "plans_identifier": plans,
        "checkpoint_name": "checkpoint_final.pth",
        "results_root": "nnUNet_results",
        "target": {"version": TARGET_VERSION, "mapping": TARGET_MAPPING},
        "artifacts": {
            "split_manifest": _artifact(manifest, root),
            "splits_final": _artifact(splits, root),
            "dataset_json": _artifact(dataset_json, root),
            "plans_json": _artifact(plans_json, root),
            "derived_dataset_provenance": _artifact(provenance, root),
            "derived_image_hashes": _artifact(image_hashes, root),
            "derived_label_hashes": _artifact(label_hashes, root),
        },
        "folds": folds,
    }))
    return bundle


def test_bundle_validates_protocol_and_resolves_oof_fold(tmp_path: Path) -> None:
    bundle = load_and_validate_model_bundle(make_bundle(tmp_path))
    assert bundle.evidence_status == "EXPLORATORY"
    assert bundle.validation_fold_counts == {"0": 75, "1": 74, "2": 74}
    case = resolve_oof_case(bundle, "case_004")
    assert case.fold == "1"
    with pytest.raises(ValueError, match="Wrong OOF fold"):
        resolve_oof_case(bundle, "case_004", "2")
    with pytest.raises(ValueError, match="role=development"):
        resolve_oof_case(bundle, "locked_000")
    with pytest.raises(ValueError, match="exactly once"):
        resolve_oof_case(bundle, "missing")


def test_frozen_manifest_is_formal(tmp_path: Path) -> None:
    bundle = load_and_validate_model_bundle(make_bundle(tmp_path, manifest_status="MSD_TASK07_CT_SPLIT_FROZEN_V1"))
    assert bundle.evidence_status == "FORMAL"


def test_bundle_rejects_hash_mismatch(tmp_path: Path) -> None:
    bundle_path = make_bundle(tmp_path)
    payload = json.loads(bundle_path.read_text())
    (bundle_path.parent / payload["artifacts"]["plans_json"]["path"]).write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_and_validate_model_bundle(bundle_path)


def test_bundle_rejects_missing_artifact_and_duplicate_manifest_case(tmp_path: Path) -> None:
    bundle_path = make_bundle(tmp_path)
    payload = json.loads(bundle_path.read_text())
    plans = bundle_path.parent / payload["artifacts"]["plans_json"]["path"]
    plans.unlink()
    with pytest.raises(ValueError, match="does not exist"):
        load_and_validate_model_bundle(bundle_path)

    bundle_path = make_bundle(tmp_path / "duplicate")
    payload = json.loads(bundle_path.read_text())
    manifest = bundle_path.parent / payload["artifacts"]["split_manifest"]["path"]
    lines = manifest.read_text().splitlines()
    manifest.write_text("\n".join(lines + [lines[1]]) + "\n")
    payload["artifacts"]["split_manifest"]["sha256"] = sha256_file(manifest)
    bundle_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="unique"):
        load_and_validate_model_bundle(bundle_path)


def _fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("torch")
    module.__version__ = "test-torch"
    module.cuda = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", module)


def test_nnunet_backend_runs_exactly_one_oof_fold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = load_and_validate_model_bundle(make_bundle(tmp_path))
    case = resolve_oof_case(bundle, "case_004")
    _fake_torch(monkeypatch)
    monkeypatch.setattr(backends, "version", lambda package: "2.6.2")
    monkeypatch.setattr(backends.shutil, "which", lambda executable: "/usr/bin/nnUNetv2_predict")
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"], captured["env"] = command, kwargs["env"]
        input_dir = Path(command[command.index("-i") + 1])
        output_dir = Path(command[command.index("-o") + 1])
        image = nib.load(str(input_dir / "case_004_0000.nii.gz"))
        data = np.zeros(image.shape, dtype=np.uint8); data[1:3, 1:3, 1:3] = 1
        nib.save(nib.Nifti1Image(data, image.affine), output_dir / "case_004.nii.gz")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(backends.subprocess, "run", fake_run)
    image = nib.Nifti1Image(np.zeros((5, 6, 7), dtype=np.float32), np.eye(4))
    result = NnUNetBackend(bundle, case).predict(image, device="cuda")
    assert captured["command"][captured["command"].index("-f") + 1] == "1"
    assert captured["env"]["nnUNet_results"] == str(bundle.results_root)
    assert result.provenance["prediction_fold"] == "1"
    assert result.provenance["target_mapping"] == TARGET_MAPPING


def test_nnunet_backend_reports_process_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = load_and_validate_model_bundle(make_bundle(tmp_path))
    _fake_torch(monkeypatch)
    monkeypatch.setattr(backends, "version", lambda package: "2.6.2")
    monkeypatch.setattr(backends.shutil, "which", lambda executable: "/usr/bin/nnUNetv2_predict")
    monkeypatch.setattr(
        backends.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.CalledProcessError(2, args[0], stderr="predict failed")
        ),
    )
    with pytest.raises(RuntimeError, match="predict failed"):
        NnUNetBackend(bundle, resolve_oof_case(bundle, "case_000")).predict(
            nib.Nifti1Image(np.zeros((2, 2, 2)), np.eye(4)), device="cuda"
        )


def test_nnunet_backend_rejects_missing_prediction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = load_and_validate_model_bundle(make_bundle(tmp_path))
    _fake_torch(monkeypatch)
    monkeypatch.setattr(backends, "version", lambda package: "2.6.2")
    monkeypatch.setattr(backends.shutil, "which", lambda executable: "/usr/bin/nnUNetv2_predict")
    monkeypatch.setattr(
        backends.subprocess, "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout="ok", stderr=""),
    )
    with pytest.raises(RuntimeError, match="did not produce"):
        NnUNetBackend(bundle, resolve_oof_case(bundle, "case_000")).predict(
            nib.Nifti1Image(np.zeros((2, 2, 2)), np.eye(4)), device="cuda"
        )


class PerfectBackend:
    def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
        data = np.zeros(image.shape, dtype=np.uint8)
        data[3:10, 4:12, 2:18] = 1
        return BackendResult(
            mask=nib.Nifti1Image(data, image.affine),
            provenance={
                "name": "fake-nnunet", "case_id": "case_004", "case_role": "development",
                "prediction_fold": "1", "evidence_status": "EXPLORATORY",
                "target_version": TARGET_VERSION, "target_mapping": TARGET_MAPPING,
            },
        )


def _demo_inputs(tmp_path: Path) -> tuple[Path, Path]:
    image_path, reference_path = tmp_path / "case_004_0000.nii.gz", tmp_path / "case_004.nii.gz"
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    image = np.linspace(-150, 250, 12 * 16 * 20, dtype=np.float32).reshape(12, 16, 20)
    reference = np.zeros(image.shape, dtype=np.uint8); reference[3:10, 4:12, 2:18] = 1
    nib.save(nib.Nifti1Image(image, affine), image_path)
    nib.save(nib.Nifti1Image(reference, affine), reference_path)
    return image_path, reference_path


def test_demo_writes_metrics_overlays_and_atomic_evidence_pack(tmp_path: Path) -> None:
    image, reference = _demo_inputs(tmp_path)
    artifacts = run_demo(image, reference, tmp_path / "demo", backend=PerfectBackend(), device="cuda")
    assert artifacts.metrics["dice"] == pytest.approx(1.0)
    assert artifacts.metrics["hd95_mm"] == pytest.approx(0.0)
    assert artifacts.metrics["false_positive_volume_ml"] == pytest.approx(0.0)
    assert artifacts.metrics["case_count"] == 1
    assert artifacts.metrics["display_slices"]["axial"] == [4, 7, 10, 13, 16]
    expected = {
        "prediction.nii.gz", "run_metadata.json", "metrics.json", "overlay_axial.png",
        "overlay_coronal.png", "overlay_sagittal.png", "demo_summary.md", "demo_evidence.zip",
    }
    assert {path.name for path in artifacts.output_dir.iterdir()} == expected


def test_demo_failure_leaves_no_partial_output(tmp_path: Path) -> None:
    image, reference = _demo_inputs(tmp_path)

    class Failure:
        def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
            raise RuntimeError("failed")

    with pytest.raises(RuntimeError, match="failed"):
        run_demo(image, reference, tmp_path / "demo", backend=Failure(), device="cuda")
    assert not (tmp_path / "demo").exists()


def test_demo_records_empty_prediction_as_failure_evidence(tmp_path: Path) -> None:
    image, reference = _demo_inputs(tmp_path)

    class EmptyBackend:
        def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
            return BackendResult(
                mask=nib.Nifti1Image(np.zeros(image.shape, dtype=np.uint8), image.affine),
                provenance={
                    "case_id": "case_004", "case_role": "development", "prediction_fold": "1",
                    "evidence_status": "EXPLORATORY", "target_version": TARGET_VERSION,
                },
            )

    artifacts = run_demo(image, reference, tmp_path / "demo", backend=EmptyBackend(), device="cuda")
    assert artifacts.metrics["prediction_empty"] is True
    assert artifacts.metrics["dice"] == 0.0
    assert artifacts.metrics["hd95_mm"] is None


def test_demo_rejects_raw_multiclass_reference(tmp_path: Path) -> None:
    image, reference = _demo_inputs(tmp_path)
    mask = nib.load(str(reference))
    data = np.asanyarray(mask.dataobj).copy(); data[0, 0, 0] = 2
    nib.save(nib.Nifti1Image(data, mask.affine), reference)
    with pytest.raises(ValueError, match="derived binary parenchyma"):
        run_demo(image, reference, tmp_path / "demo", backend=PerfectBackend(), device="cuda")


def test_slice_selection_is_deterministic_and_spans_reference() -> None:
    reference = np.zeros((4, 5, 20), dtype=bool); reference[1:3, 1:4, 2:18] = True
    assert deterministic_demo_slices(reference)["axial"] == [4, 7, 10, 13, 16]

def test_single_fold_bundle_preserves_oof_protection(tmp_path: Path) -> None:
    bundle_path = make_bundle(tmp_path)
    payload = json.loads(bundle_path.read_text())

    for fold in ("1", "2"):
        artifact = payload["folds"].pop(fold)
        (bundle_path.parent / artifact["path"]).unlink()

    bundle_path.write_text(json.dumps(payload))
    bundle = load_and_validate_model_bundle(bundle_path)

    assert set(bundle.fold_checkpoints) == {"0"}
    assert bundle.validation_fold_counts == {"0": 75, "1": 74, "2": 74}
    assert resolve_oof_case(bundle, "case_000").fold == "0"

    with pytest.raises(ValueError, match="unavailable"):
        resolve_oof_case(bundle, "case_004")

    with pytest.raises(ValueError, match="Wrong OOF fold"):
        resolve_oof_case(bundle, "case_000", "1")

    with pytest.raises(ValueError, match="role=development"):
        resolve_oof_case(bundle, "locked_000")

def test_nnunet_predictor_uses_server_environment(tmp_path, monkeypatch):
    bundle = load_and_validate_model_bundle(make_bundle(tmp_path))
    case = resolve_oof_case(bundle, "case_000")
    _fake_torch(monkeypatch)
    monkeypatch.setattr(backends, "version", lambda package: "2.6.2")

    requested = []

    def missing_predictor(path):
        requested.append(path)
        return None

    monkeypatch.setattr(backends.shutil, "which", missing_predictor)

    image = nib.Nifti1Image(np.zeros((2, 2, 2)), np.eye(4))
    with pytest.raises(RuntimeError, match="predictor executable"):
        NnUNetBackend(bundle, case).predict(image, device="cpu")

    assert requested == [
        str(Path(sys.executable).parent / "nnUNetv2_predict")
    ]
