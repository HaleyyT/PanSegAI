"""Tests for validated inference execution and output publishing."""

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pansegai.inference.backends import BackendResult, NiftiImage
from pansegai.inference import runner


def make_input(tmp_path: Path) -> Path:
    path = tmp_path / "ct.nii.gz"
    data = np.arange(60, dtype=np.int16).reshape((3, 4, 5))
    affine = np.diag([-0.8, 0.8, 2.5, 1.0])
    nib.save(nib.Nifti1Image(data, affine), path)
    return path


def test_code_revision_reports_git_dirty_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    (tmp_path / ".git").mkdir()
    fake_source = tmp_path / "src" / "pansegai" / "inference" / "runner.py"

    monkeypatch.setattr(runner, "__file__", str(fake_source))
    monkeypatch.delenv("PANSEGAI_CODE_REVISION", raising=False)

    def fake_run(command: list[str], **_: object,) -> subprocess.CompletedProcess[str]:
        stdout = "abc123\n" if (command[1] == "rev-parse") else " M src/example.py\n"
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    assert runner._code_revision() == {"commit": "abc123", "dirty": True, "source": "git",}

@dataclass
class FakeBackend:
    """Small deterministic backend used without model dependencies."""

    foreground_voxels: int = 1
    calls: list[str] = field(default_factory=list)

    def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
        self.calls.append(device)

        data = np.zeros(image.shape, dtype=np.uint8)
        data.flat[: self.foreground_voxels] = 1
        mask = image.__class__(data, image.affine.copy(),)

        return BackendResult(mask=mask, provenance={"name": "fake", "model": "deterministic-test-model", "settings": {"foreground_voxels": self.foreground_voxels},},)


def test_successful_run_writes_verified_mask_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    input_path = make_input(tmp_path)
    output_path = tmp_path / "pancreas.nii.gz"
    backend = FakeBackend()

    monkeypatch.setattr(runner, "_code_revision", lambda: {"commit": "test-commit", "dirty": False, "source": "test",},)

    artifacts = runner.run_inference(input_path, output_path, backend=backend, device="cuda",)

    metadata_path = tmp_path / "pancreas.json"
    assert (artifacts.mask_path == output_path)
    assert (artifacts.metadata_path == metadata_path)
    assert output_path.is_file()
    assert metadata_path.is_file()
    assert (backend.calls == ["cuda"])

    saved_mask = nib.load(output_path)
    assert (saved_mask.shape == (3, 4, 5))
    assert (saved_mask.get_data_dtype() == np.dtype(np.uint8))
    np.testing.assert_allclose(saved_mask.affine, nib.load(input_path).affine,)
    np.testing.assert_array_equal(np.unique(np.asanyarray(saved_mask.dataobj)), np.array([0, 1], dtype=np.uint8),)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert (artifacts.metadata == metadata)
    assert (metadata["schema_version"] == 1)
    assert (metadata["status"] == "success")
    assert (metadata["input"]["sha256"] == hashlib.sha256(input_path.read_bytes()).hexdigest())
    assert (metadata["output"]["sha256"] == hashlib.sha256(output_path.read_bytes()).hexdigest())
    assert (metadata["output"]["foreground_voxels"] == 1)
    assert (metadata["backend"]["name"] == "fake")
    assert (metadata["code_revision"]["commit"] == "test-commit")
    assert (metadata["runtime_seconds"]["inference"] >= 0)


def test_backend_failure_leaves_no_outputs(tmp_path: Path) -> None:
    input_path = make_input(tmp_path)
    output_path = tmp_path / "pancreas.nii.gz"

    class FailingBackend:
        def predict(self, image: NiftiImage, *, device: str,) -> BackendResult:
            raise RuntimeError("backend failed")

    with pytest.raises(RuntimeError, match="backend failed"):
        runner.run_inference(input_path, output_path, backend=FailingBackend(), device="cpu",)

    assert not output_path.exists()
    assert not (tmp_path / "pancreas.json").exists()


def test_invalid_backend_mask_leaves_no_outputs(tmp_path: Path) -> None:
    input_path = make_input(tmp_path)
    output_path = tmp_path / "pancreas.nii.gz"

    class WrongGridBackend:
        def predict(self, image: NiftiImage, *, device: str,) -> BackendResult:
            mask = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), image.affine,)
            return BackendResult(mask=mask, provenance={"name": "wrong-grid"})

    with pytest.raises(ValueError, match="Shape mismatch"):
            runner.run_inference(input_path, output_path, backend=WrongGridBackend(), device="cpu",)

    assert not output_path.exists()
    assert not (tmp_path / "pancreas.json").exists()


@pytest.mark.parametrize("existing_name", ["pancreas.nii.gz", "pancreas.json"],)
def test_existing_artifact_blocks_backend_before_inference(tmp_path: Path, existing_name: str,) -> None:
    input_path = make_input(tmp_path)
    output_path = tmp_path / "pancreas.nii.gz"
    existing = tmp_path / existing_name
    existing.write_bytes(b"existing artifact")
    backend = FakeBackend()

    with pytest.raises(ValueError, match="--overwrite"):
        runner.run_inference(input_path, output_path, backend=backend, device="cpu",)

    assert (backend.calls == [])
    assert (existing.read_bytes() == b"existing artifact")


def test_overwrite_replaces_mask_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    input_path = make_input(tmp_path)
    output_path = tmp_path / "pancreas.nii.gz"
    metadata_path = tmp_path / "pancreas.json"
    output_path.write_bytes(b"old mask")
    metadata_path.write_text("old metadata", encoding="utf-8")

    monkeypatch.setattr(runner, "_code_revision", lambda: {"commit": "test-commit", "dirty": False, "source": "test",},)

    runner.run_inference(input_path, output_path, backend=FakeBackend(foreground_voxels=2), device="cpu", overwrite=True,)

    saved_mask = nib.load(output_path)
    assert (np.count_nonzero(np.asanyarray(saved_mask.dataobj)) == 2)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert (metadata["output"]["foreground_voxels"] == 2)
    assert (metadata["output"]["sha256"] == hashlib.sha256(output_path.read_bytes()).hexdigest())


def test_unserialisable_metadata_leaves_no_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    input_path = make_input(tmp_path)
    output_path = tmp_path / "pancreas.nii.gz"

    class InvalidMetadataBackend:
        def predict(self, image: NiftiImage, *, device: str,) -> BackendResult:
            data = np.zeros(image.shape, dtype=np.uint8)
            mask = image.__class__(data, image.affine.copy())
            return BackendResult(mask=mask, provenance={"invalid": object()},)

    monkeypatch.setattr(runner, "_code_revision", lambda: {"commit": "test-commit", "dirty": False, "source": "test",},)

    with pytest.raises(TypeError):
        runner.run_inference(input_path, output_path, backend=InvalidMetadataBackend(), device="cpu",)

    assert not output_path.exists()
    assert not (tmp_path / "pancreas.json").exists()