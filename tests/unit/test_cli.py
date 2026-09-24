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
