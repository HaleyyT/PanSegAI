"""Tests for the `pansegai visualize` command."""

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import pansegai.cli.main as cli


@pytest.fixture
def scan_path(tmp_path: Path) -> Path:
    path = tmp_path / "ct.nii.gz"
    data = np.arange(2 * 3 * 4, dtype=np.int16).reshape((2, 3, 4))
    nib.save(nib.Nifti1Image(data, np.diag([-0.8, 0.8, 2.5, 1.0])), path)
    return path


@pytest.fixture
def mask_path(tmp_path: Path, scan_path: Path) -> Path:
    path = tmp_path / "mask.nii.gz"
    data = np.zeros((2, 3, 4), dtype=np.uint8)
    data[0, 0, 0] = 1
    nib.save(nib.Nifti1Image(data, nib.load(scan_path).affine), path)
    return path


def test_help_lists_expected_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["visualize", "--help"])

    assert (exit_info.value.code == 0)
    assert "--image" in capsys.readouterr().out


def test_missing_required_flags_exit_with_code_two(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["visualize"])

    assert (exit_info.value.code == 2)
    assert "--image" in capsys.readouterr().err


def test_missing_scan_file_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    status = cli.main(["visualize", "--image", str(tmp_path / "missing.nii.gz"), "--output", str(tmp_path / "out.png"),])

    assert (status == 2)
    assert "does not exist" in capsys.readouterr().err


def test_scan_only_render_writes_png(scan_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "out.png"
    status = cli.main(["visualize", "--image", str(scan_path), "--output", str(output)])

    assert (status == 0)
    assert output.is_file()
    assert "Saved axial slice" in capsys.readouterr().out


def test_overlay_is_the_default_mode_when_mask_given(scan_path: Path, mask_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],) -> None:
    output = tmp_path / "out.png"
    status = cli.main(["visualize", "--image", str(scan_path), "--mask", str(mask_path), "--output", str(output)])

    assert (status == 0)
    assert "(overlay)" in capsys.readouterr().out


def test_mask_mode_without_mask_is_rejected(scan_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "out.png"
    status = cli.main(["visualize", "--image", str(scan_path), "--mode", "mask", "--output", str(output)])

    assert (status == 2)
    assert "requires --mask" in capsys.readouterr().err
    assert not output.exists()


def test_out_of_range_slice_is_rejected(scan_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "out.png"
    status = cli.main(["visualize", "--image", str(scan_path), "--axis", "axial", "--slice", "99", "--output", str(output)])

    assert (status == 2)
    assert "out of range" in capsys.readouterr().err


def test_interactive_mode_walks_slices_and_quits(scan_path: Path, mask_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],) -> None:
    output = tmp_path / "out.png"
    responses = iter(["2", "coronal", "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(responses))

    status = cli.main(["visualize", "--image", str(scan_path), "--mask", str(mask_path), "--output", str(output), "--interactive",])

    assert (status == 0)
    out = capsys.readouterr().out
    assert "[axial 2/4, overlay] saved to" in out  # initial render, middle slice
    assert "[axial 3/4, overlay] saved to" in out  # after jumping to slice 2
    assert "[coronal 2/3, overlay] saved to" in out  # after switching plane
    assert output.is_file()


def test_interactive_mode_rejects_mode_without_mask(scan_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],) -> None:
    output = tmp_path / "out.png"
    responses = iter(["overlay", "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(responses))

    status = cli.main(["visualize", "--image", str(scan_path), "--output", str(output), "--interactive"])

    assert (status == 0)
    assert "needs a mask" in capsys.readouterr().out
