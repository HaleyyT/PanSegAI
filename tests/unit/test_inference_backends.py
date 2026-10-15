"""Tests for inference backends without model downloads."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Callable

import nibabel as nib
import numpy as np
import pytest

from pansegai.inference import backends


def make_image() -> nib.Nifti1Image:
    data = np.zeros((3, 4, 5), dtype=np.int16)
    affine = np.diag([-0.8, 0.8, 2.5, 1.0])
    return nib.Nifti1Image(data, affine)


def install_fake_dependencies(monkeypatch: pytest.MonkeyPatch, implementation: Callable[..., object], *, cuda_available: bool = True,) -> None:
    torch_module = ModuleType("torch")
    setattr(torch_module, "__version__", "test-torch")
    setattr(torch_module, "cuda", SimpleNamespace(is_available=lambda: cuda_available),)

    package_module = ModuleType("totalsegmentator")
    api_module = ModuleType("totalsegmentator.python_api")
    setattr(package_module, "__path__", [])
    setattr(package_module, "python_api", api_module)
    setattr(api_module, "totalsegmentator", implementation)

    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "totalsegmentator", package_module)
    monkeypatch.setitem(sys.modules, "totalsegmentator.python_api", api_module,)
    monkeypatch.setattr(backends, "version", lambda package: "2.18.0",)


@pytest.mark.parametrize(("device", "api_device"), [("cpu", "cpu"), ("cuda", "gpu")],)
def test_predicts_binary_mask_and_records_settings(monkeypatch: pytest.MonkeyPatch, device: str, api_device: str,) -> None:
    captured: dict[str, object] = {}

    def fake_totalsegmentator(*, input: backends.NiftiImage, output: Path, **settings: object,) -> None:
        captured.update(settings)
        mask = np.zeros(input.shape, dtype=np.uint8)
        mask[1, 1, 1] = 1
        nib.save(nib.Nifti1Image(mask, input.affine, input.header.copy()), output / "pancreas.nii.gz",)

    install_fake_dependencies(monkeypatch, fake_totalsegmentator)

    result = backends.TotalSegmentatorBackend(fast=True).predict(make_image(), device=device,)

    np.testing.assert_array_equal(np.unique(np.asanyarray(result.mask.dataobj)), np.array([0, 1]),)
    assert isinstance(result.mask.dataobj, np.ndarray)
    assert (captured["device"] == api_device)
    assert (captured["roi_subset"] == ["pancreas"])
    assert captured["fast"] is True
    assert (result.provenance["package_version"] == "2.18.0")
    assert (result.provenance["torch_version"] == "test-torch")
    assert (result.provenance["settings"] == captured)


def test_rejects_unknown_device() -> None:
    with pytest.raises(ValueError, match="TotalSegmentator supports"):
        backends.TotalSegmentatorBackend().predict(make_image(), device="mps",)


def test_rejects_unavailable_cuda_before_inference(monkeypatch: pytest.MonkeyPatch,) -> None:
    calls: list[dict[str, object]] = []

    def fake_totalsegmentator(**settings: object) -> None:
        calls.append(settings)

    install_fake_dependencies(monkeypatch, fake_totalsegmentator, cuda_available=False,)

    with pytest.raises(RuntimeError, match="cannot access a CUDA device"):
        backends.TotalSegmentatorBackend().predict(make_image(), device="cuda",)

    assert (calls == [])


def test_reports_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch,) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    with pytest.raises(RuntimeError) as error:
        backends.TotalSegmentatorBackend().predict(make_image(), device="cpu",)

    assert ".[inference]" in str(error.value)


def test_reports_missing_pancreas_mask(monkeypatch: pytest.MonkeyPatch,) -> None:
    def fake_totalsegmentator(**settings: object) -> None:
        return None

    install_fake_dependencies(monkeypatch, fake_totalsegmentator)

    with pytest.raises(RuntimeError, match="did not produce pancreas.nii.gz",):
        backends.TotalSegmentatorBackend().predict(make_image(), device="cpu",)


def test_converts_backend_system_exit_to_runtime_error(monkeypatch: pytest.MonkeyPatch,) -> None:
    def fake_totalsegmentator(**settings: object) -> None:
        raise SystemExit(7)

    install_fake_dependencies(monkeypatch, fake_totalsegmentator)

    with pytest.raises(RuntimeError, match="exit code: 7"):
        backends.TotalSegmentatorBackend().predict(make_image(), device="cpu",)


def test_rejects_unreviewed_totalsegmentator_version_before_prediction(monkeypatch):
    calls = []
    install_fake_dependencies(monkeypatch, lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(backends, "version", lambda package: "2.17.0")
    with pytest.raises(RuntimeError, match="2.18.0 is required"):
        backends.TotalSegmentatorBackend().predict(make_image(), device="cpu")
    assert calls == []


@pytest.mark.parametrize('device,upstream', [('cpu','cpu'),('cuda','gpu')])
def test_mri_total_uses_full_scan_standard_resolution(monkeypatch,device,upstream):
    calls=[]
    def fake(input,output,**settings):
        calls.append(settings)
        nib.save(nib.Nifti1Image(np.zeros(input.shape,dtype=np.uint8),input.affine),output/'pancreas.nii.gz')
    install_fake_dependencies(monkeypatch,fake)
    result=backends.TotalSegmentatorBackend(task='total_mr').predict(make_image(),device=device)
    assert calls[0]['task']=='total_mr'
    assert calls[0]['roi_subset'] is None
    assert calls[0]['fast'] is False and calls[0]['robust_crop'] is False
    assert calls[0]['device']==upstream
    assert result.provenance['modality']=='MRI_T2'
    assert result.provenance['model']=='TotalSegmentator/total_mr'


def test_mri_total_rejects_changed_resolution_before_inference():
    with pytest.raises(ValueError,match='standard-resolution'):
        backends.TotalSegmentatorBackend(task='total_mr',fast=True).predict(make_image(),device='cpu')
