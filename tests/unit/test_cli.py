"""Tests for the PanSegAI command-line interface."""

from pathlib import Path

import pytest

import pansegai.cli.main as cli
from pansegai.inference.backends import TotalSegmentatorBackend
from pansegai.inference.runner import RunArtifacts


@pytest.mark.parametrize(("arguments", "expected"), [(["--help"], "PanSegAI pancreas segmentation tooling"), (["infer", "--help"], "--device {auto,cpu,cuda,mps}"),],)
def test_help_exits_successfully(arguments: list[str], expected: str, capsys: pytest.CaptureFixture[str],) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(arguments)

    assert (exit_info.value.code == 0)
    assert expected in capsys.readouterr().out


@pytest.mark.parametrize(("arguments", "expected"), [(["infer"], "--input"), (["infer", "--input", "ct.nii.gz", "--output", "mask.nii.gz", "--device", "metal",], "invalid choice",),],)
def test_parser_error_exit_with_code_two(arguments: list[str], expected: str, capsys: pytest.CaptureFixture[str],) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(arguments)

    assert (exit_info.value.code == 2)
    assert expected in capsys.readouterr().err


def test_missing_input_is_rejected_before_inference(tmp_path: Path, capsys: pytest.CaptureFixture[str],) -> None:
    status = cli.main(["infer", "--input", str(tmp_path / "missing.nii.gz"), "--output", str(tmp_path / "pancreas.nii.gz"),])

    assert (status == 2)
    assert "does not exist" in capsys.readouterr().err


def test_success_reports_artifact_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],) -> None:
    input_path = tmp_path / "ct.nii.gz"
    output_path = tmp_path / "pancreas.nii.gz"
    metadata_path = tmp_path / "pancreas.json"
    captured: dict[str, object] = {}

    def fake_run_inference(input_argument: Path, output_argument: Path, *, backend: TotalSegmentatorBackend, device: str, overwrite: bool,) -> RunArtifacts:
        captured.update({"input": input_argument, "output": output_argument, "backend": backend, "device": device, "overwrite": overwrite,})
        return RunArtifacts(mask_path=output_path, metadata_path=metadata_path, metadata={},)

    monkeypatch.setattr(cli, "run_inference", fake_run_inference)
    monkeypatch.setattr(cli, "choose_device", lambda requested, **_kwargs: requested)

    status = cli.main(["infer", "--input", str(input_path), "--output", str(output_path), "--device", "cuda", "--fast", "--overwrite",])

    assert (status == 0)
    assert (captured["input"] == input_path)
    assert (captured["output"] == output_path)
    assert (captured["device"] == "cuda")
    assert captured["overwrite"] is True

    backend = captured["backend"]
    assert isinstance(backend, TotalSegmentatorBackend)
    assert backend.fast is True

    output = capsys.readouterr().out
    assert str(output_path) in output
    assert str(metadata_path) in output


def test_backend_failure_returns_code_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],) -> None:
    def failing_run(*args: object, **kwargs: object) -> RunArtifacts:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(cli, "run_inference", failing_run)

    status = cli.main(["infer", "--input", str(tmp_path / "ct.nii.gz"), "--output", str(tmp_path / "pancreas.nii.gz"),])

    assert (status == 1)
    assert "model unavailable" in capsys.readouterr().err


@pytest.mark.parametrize("requested,resolved", [("cpu", "cpu"), ("cuda", "cuda"), ("auto", "cpu")])
def test_model_device_selection_and_provenance(tmp_path, monkeypatch, requested, resolved):
    import json
    mask = tmp_path / "mask.nii"
    metadata = tmp_path / "mask.json"
    seen = []
    def choose(value, *, allow_mps):
        assert value == requested
        assert allow_mps is False
        return resolved
    def predict(image, output, *, backend, device, overwrite):
        seen.append(device)
        metadata.write_text("{}")
        return RunArtifacts(mask_path=mask, metadata_path=metadata, metadata={})
    monkeypatch.setattr(cli, "choose_device", choose)
    monkeypatch.setattr(cli, "run_inference", predict)
    assert cli.main(["infer", "--model", "totalsegmentator", "--device", requested,
                     "--input", str(tmp_path/"scan.nii"), "--output", str(mask)]) == 0
    assert seen == [resolved]
    data = json.loads(metadata.read_text())
    assert data["requested_device"] == requested
    assert data["resolved_device"] == resolved
    assert data["model_selection"]["id"] == "totalsegmentator"


def test_explicit_unavailable_cuda_never_starts_cli_inference(tmp_path, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("CUDA unavailable")
    monkeypatch.setattr(cli, "choose_device", fail)
    monkeypatch.setattr(cli, "run_inference", lambda *args, **kwargs: pytest.fail("inference must not start"))
    assert cli.main(["infer", "--model", "totalsegmentator", "--device", "cuda",
                     "--input", str(tmp_path/"scan.nii"), "--output", str(tmp_path/"mask.nii")]) == 1
    assert "CUDA unavailable" in capsys.readouterr().err


def test_totalsegmentator_review_merges_reference_and_labels_pancreas(tmp_path, monkeypatch):
    import json
    import nibabel as nib
    import numpy as np
    import pansegai.inference.demo as demo
    from types import SimpleNamespace
    image = tmp_path / "scan.nii"
    reference = tmp_path / "reference.nii"
    mask = tmp_path / "mask.nii"
    metadata = tmp_path / "mask.json"
    values = np.zeros((3, 4, 5), dtype=np.uint8)
    values[1, 1, 1] = 1
    values[1, 1, 2] = 2
    nib.save(nib.Nifti1Image(values, np.eye(4)), reference)
    nib.save(nib.Nifti1Image((values > 0).astype(np.uint8), np.eye(4)), mask)
    captured = {}
    def render(**kwargs):
        captured.update(kwargs)
        kwargs["output_dir"].mkdir()
        return SimpleNamespace(output_dir=kwargs["output_dir"])
    def predict(*args, **kwargs):
        metadata.write_text("{}")
        return RunArtifacts(mask_path=mask, metadata_path=metadata, metadata={})
    monkeypatch.setattr(cli, "run_inference", predict)
    monkeypatch.setattr(demo, "render_demo_views", render)
    out = tmp_path / "review"
    assert cli.main(["infer", "--model", "totalsegmentator", "--device", "cpu",
                     "--input", str(reference), "--output", str(mask),
                     "--reference", str(reference), "--overlay-dir", str(out)]) == 0
    assert captured["label_names"] == {1: "pancreas"}
    assert json.loads((out / "metrics.json").read_text())["foreground_mean_dice"] == 1.0
