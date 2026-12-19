"""Runtime contracts without pretending mocked commands are GPU training."""
import ast
import json
from pathlib import Path

import numpy as np
import nibabel as nib
import pytest

from pansegai.data.mri_audit import content_digest
from pansegai.data.mri_governed_workflow import file_hash, seal, write_json
from scripts import run_mri_approved_kaggle as runtime


ROOT = Path(__file__).resolve().parents[1]


def test_notebooks_compile_and_explicit_single_folds():
    notebooks = sorted((ROOT / "notebooks").glob("04-0[3456]_mri_protocol*_v1.ipynb"))
    if not notebooks:
        pytest.skip("Requires the original generated experiment notebooks")
    assert len(notebooks) == 4
    for index, path in enumerate(notebooks):
        notebook = json.loads(path.read_text())
        source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
        ast.parse(source)
        assert "subprocess.run(command, check=True)" in source
        assert "nnunetv2==2.8.1" in source
        if index:
            assert f"FOLD_TO_TRAIN = {index - 1}" in source


def test_canonical_check_requires_voxels_and_geometry(tmp_path):
    data = np.arange(64, dtype=np.int16).reshape(4, 4, 4)
    path = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    fingerprint = {"case_id": "TEST", "image_sha256": "0" * 64,
                   "image_content_sha256": content_digest(data, np.eye(4))}
    runtime.source_matches(path, fingerprint, "image")
    altered = np.eye(4)
    altered[0, 3] = 1
    nib.save(nib.Nifti1Image(data, altered), path)
    with pytest.raises(ValueError, match="geometry mismatch"):
        runtime.source_matches(path, fingerprint, "image")


def test_gzip_extraction_allowed_but_extra_source_rejected(tmp_path):
    import gzip
    data = np.arange(64, dtype=np.int16).reshape(4, 4, 4)
    for name in ("image.nii.gz", "mask.nii.gz"):
        nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / name)
    (tmp_path / "mri_source_scope.json").write_text("immutable scope")
    seal(tmp_path)
    dev = [{"source_image_path": "image.nii.gz", "source_mask_path": "mask.nii.gz"}]
    image = tmp_path / "image.nii.gz"
    fingerprint = {"case_id": "TEST", "image_sha256": file_hash(image),
                   "image_content_sha256": content_digest(data, np.eye(4))}
    with gzip.open(image, "rb") as stream:
        (tmp_path / "image.nii").write_bytes(stream.read())
    image.unlink()
    paths = runtime.resolve_portable_source(tmp_path, dev)
    runtime.source_matches(paths["image.nii.gz"], fingerprint, "image")
    nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / "locked_case.nii.gz")
    with pytest.raises(ValueError, match="locked NIfTI"):
        runtime.resolve_portable_source(tmp_path, dev)


def training_fixture(tmp_path):
    protocol = tmp_path / "protocol"
    protocol.mkdir()
    (protocol / "manifest.csv").write_text("frozen manifest identity")
    splits = [{"train": ["B", "C"], "val": ["A"]},
              {"train": ["A", "C"], "val": ["B"]},
              {"train": ["A", "B"], "val": ["C"]}]
    write_json(protocol / "splits_final.json", splits)
    artifact = tmp_path / "input" / "saved_preprocessing"
    preprocessed = artifact / "nnUNet_preprocessed" / "Dataset902_Test"
    preprocessed.mkdir(parents=True)
    (artifact / "nnUNet_raw").mkdir()
    write_json(preprocessed / "splits_final.json", splits)
    write_json(artifact / "mri_preprocessing_contract.json", {
        "status": "PREPROCESSING_COMPLETE", "protocol_manifest_sha256": file_hash(protocol / "manifest.csv"),
        "case_ids": ["A", "B", "C"], "nnunet_version": "2.8.1", "dataset_name": "Dataset902_Test", "splits": splits})
    seal(artifact, "artifact_integrity.json")
    policy = {"dataset_id": 902, "configuration": "3d_fullres", "trainer": "nnUNetTrainer_100epochs",
              "nnunet_version": "2.8.1", "training_timeout_seconds": 30600}
    dev = [{"source_case_id": c, "target_version": "binary_mri_v1"} for c in ["A", "B", "C"]]
    output = tmp_path / "output"
    output.mkdir()
    return protocol, artifact, policy, dev, output, splits


def test_training_command_uses_100_epochs_and_checks_validation(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch", reason="Optional CPU training-command contract test")
    protocol, artifact, policy, dev, output, splits = training_fixture(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    observed = []
    def fake_run(command, log, env, timeout):
        observed.append(command)
        assert timeout == 30600
        fold = output / "nnUNet_results" / "model" / "fold_2"
        (fold / "validation").mkdir(parents=True)
        (fold / "checkpoint_final.pth").write_bytes(b"TEST_FIXTURE_NOT_MODEL")
        (fold / "validation" / "C.nii.gz").write_bytes(b"TEST_FIXTURE_NOT_PREDICTION")
    monkeypatch.setattr(runtime, "run_command", fake_run)
    runtime.train(artifact.parent, output, protocol, policy, dev, 2)
    assert observed[0] == ["nnUNetv2_train", "902", "3d_fullres", "2", "-tr", "nnUNetTrainer_100epochs", "--npz", "-device", "cuda"]
    contract = json.loads((output / "mri_training_contract.json").read_text())
    assert contract["split"] == splits[2] and contract["epochs"] == 100


def test_wrong_protocol_rejected_before_training(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch", reason="Optional CPU training-command contract test")
    protocol, artifact, policy, dev, output, _ = training_fixture(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    (protocol / "manifest.csv").write_text("different frozen membership")
    with pytest.raises(ValueError, match="contract mismatch"):
        runtime.train(artifact.parent, output, protocol, policy, dev, 0)


def test_source_or_artifact_tampering_rejected_before_training(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch", reason="Optional CPU training-command contract test")
    protocol, artifact, policy, dev, output, _ = training_fixture(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    (artifact / "nnUNet_preprocessed" / "Dataset902_Test" / "splits_final.json").write_text("[]")
    with pytest.raises(ValueError, match="hash mismatch"):
        runtime.train(artifact.parent, output, protocol, policy, dev, 0)
