"""Tests for the interactive `pansegai review` command."""

from pathlib import Path

import nibabel as nib
import numpy as np
import pansegai.cli.review as review
import pytest

import pansegai.cli.main as cli


@pytest.fixture(autouse=True)
def synthetic_legacy_assets(tmp_path_factory, monkeypatch):
    """Exercise the original review contract using generated volumes only."""
    folder = tmp_path_factory.mktemp('synthetic-legacy-review')
    scan = np.zeros((192, 192, 40), dtype=np.int16)
    mask = np.zeros(scan.shape, dtype=np.uint8)
    scan[40:150, 35:150, :] = 35
    mask[80:105, 70:125, 12:28] = 1
    for name, values in [('ct_scan.nii.gz', scan), ('pancreas_mask.nii.gz', mask)]:
        nib.save(nib.Nifti1Image(values, np.eye(4)), folder / name)
    monkeypatch.setattr(review, 'ASSETS_DIR', folder)
    monkeypatch.setattr(review, 'SAMPLE_SCAN', folder / 'ct_scan.nii.gz')
    monkeypatch.setattr(review, 'SAMPLE_MASK', folder / 'pancreas_mask.nii.gz')


def _run(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> int:
    replies = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(replies))
    return cli.main(["review"])


def test_saves_nifti_mask_and_overlay_in_same_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # scan, plane, slice, 4: folder, 5: visualisation + another?, run again?
    status = _run(monkeypatch, ["", "1", "", str(tmp_path), "", "n", "n"])

    assert (status == 0)
    assert nib.load(tmp_path / "pancreas_mask.nii.gz").shape == (192, 192, 40)
    assert (tmp_path / "visualisation_scan_mask_overlay_axial_19.png").is_file()
    assert "isn't connected" in capsys.readouterr().out


def test_skipping_visualisation_saves_only_the_mask(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    status = _run(monkeypatch, ["", "1", "18", str(tmp_path), "1", "n"])

    assert (status == 0)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["pancreas_mask.nii.gz"]
    out = capsys.readouterr().out
    assert "Thank you for using PanSegAI" in out
    assert str(tmp_path / "pancreas_mask.nii.gz") in out


def test_saves_several_visualisations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    status = _run(monkeypatch, ["", "2", "", str(tmp_path), "2", "y", "3", "n", "n"])

    assert (status == 0)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "pancreas_mask.nii.gz",
        "visualisation_mask_coronal_95.png",
        "visualisation_scan_mask_overlay_coronal_95.png",
    ]


def test_existing_file_is_kept_when_overwrite_declined(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    existing = tmp_path / "pancreas_mask.nii.gz"
    existing.write_text("keep me")

    status = _run(monkeypatch, ["", "1", "", str(tmp_path), "n", "2", "n", "n"])

    assert (status == 0)
    assert existing.read_text() == "keep me"
    assert (tmp_path / "visualisation_mask_axial_19.png").is_file()


def test_file_given_as_folder_is_reprompted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    not_a_folder = tmp_path / "file.txt"
    not_a_folder.write_text("")

    status = _run(monkeypatch, ["", "1", "", str(not_a_folder), str(tmp_path / "out"), "1", "n"])

    assert (status == 0)
    assert "is a file, not a folder" in capsys.readouterr().out
    assert (tmp_path / "out" / "pancreas_mask.nii.gz").is_file()
