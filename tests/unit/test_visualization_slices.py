"""Tests for headless slice extraction and rendering."""

from pathlib import Path

import matplotlib.image as mpimg
import nibabel as nib
import numpy as np
import pytest

from pansegai.visualization import slices


@pytest.fixture
def scan_path(tmp_path: Path) -> Path:
    path = tmp_path / "ct.nii.gz"
    data = np.arange(2 * 3 * 4, dtype=np.int16).reshape((2, 3, 4))
    affine = np.diag([-0.8, 0.8, 2.5, 1.0])
    nib.save(nib.Nifti1Image(data, affine), path)
    return path


def make_mask(tmp_path: Path, shape: tuple[int, int, int], affine: np.ndarray, name: str = "mask.nii.gz",) -> Path:
    path = tmp_path / name
    data = np.zeros(shape, dtype=np.uint8)
    data[0, 0, 0] = 1
    nib.save(nib.Nifti1Image(data, affine), path)
    return path


@pytest.mark.parametrize(("axis", "expected_count"), [("axial", 4), ("coronal", 3), ("sagittal", 2)],)
def test_slice_count_matches_shape(axis: str, expected_count: int) -> None:
    assert (slices.slice_count((2, 3, 4), axis) == expected_count)


def test_middle_slice_is_centred() -> None:
    assert (slices.middle_slice((2, 3, 5), "axial") == 2)


def test_extract_slice_matches_expected_plane() -> None:
    data = np.arange(2 * 3 * 4).reshape((2, 3, 4))

    axial = slices.extract_slice(data, "axial", 1)
    np.testing.assert_array_equal(axial, data[:, :, 1].T)

    coronal = slices.extract_slice(data, "coronal", 1)
    np.testing.assert_array_equal(coronal, data[:, 1, :].T)

    sagittal = slices.extract_slice(data, "sagittal", 1)
    np.testing.assert_array_equal(sagittal, data[1, :, :].T)


def test_extract_slice_rejects_out_of_range_index() -> None:
    data = np.zeros((2, 3, 4))

    with pytest.raises(ValueError, match="out of range"):
        slices.extract_slice(data, "axial", 4)


def test_render_scan_only_stretches_to_full_range() -> None:
    plane = np.array([[0.0, 10.0], [20.0, 30.0]])
    rgb = slices.render_slice(plane, None, mode="scan")

    assert (rgb.shape == (2, 2, 3))
    assert (rgb.dtype == np.uint8)
    np.testing.assert_array_equal(rgb[0, 0], [0, 0, 0])
    np.testing.assert_array_equal(rgb[1, 1], [255, 255, 255])


def test_render_mask_only_is_binary() -> None:
    plane = np.array([[0.0, 1.0], [1.0, 0.0]])
    rgb = slices.render_slice(None, plane, mode="mask")

    np.testing.assert_array_equal(rgb[0, 0], [0, 0, 0])
    np.testing.assert_array_equal(rgb[0, 1], [255, 255, 255])


def test_render_overlay_tints_mask_region_red() -> None:
    scan = np.array([[0.0, 100.0]])
    mask = np.array([[0.0, 1.0]])

    grayscale_only = slices.render_slice(scan, None, mode="scan")
    overlay = slices.render_slice(scan, mask, mode="overlay")

    np.testing.assert_array_equal(overlay[0, 0], grayscale_only[0, 0])  # untouched by the mask
    assert (overlay[0, 1, 0] >= grayscale_only[0, 1, 0])  # red boosted under the mask
    assert (overlay[0, 1, 1] < grayscale_only[0, 1, 1])  # green dampened under the mask
    assert (overlay[0, 1, 2] < grayscale_only[0, 1, 2])  # blue dampened under the mask


@pytest.mark.parametrize(("mode", "scan", "mask", "match"), [("mask", None, None, "requires a mask"), ("scan", None, None, "requires a scan"), ("overlay", np.zeros((1, 1)), None, "requires a mask"), ("bogus", np.zeros((1, 1)), None, "Unknown mode"),],)
def test_render_slice_rejects_missing_inputs(mode: str, scan: np.ndarray | None, mask: np.ndarray | None, match: str,) -> None:
    with pytest.raises(ValueError, match=match):
        slices.render_slice(scan, mask, mode=mode)


def test_save_slice_writes_a_readable_png(tmp_path: Path) -> None:
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, 0] = [255, 0, 0]
    output = tmp_path / "nested" / "slice.png"

    slices.save_slice(rgb, output)

    assert output.is_file()
    loaded = mpimg.imread(output)
    assert (loaded.shape[:2] == (2, 2))


def test_load_scan_returns_image_and_array(scan_path: Path) -> None:
    image, data = slices.load_scan(scan_path)
    assert (image.shape == (2, 3, 4))
    assert (data.shape == (2, 3, 4))
    assert (data.dtype == np.float32)


def test_load_mask_accepts_matching_binary_mask(scan_path: Path, tmp_path: Path) -> None:
    image, _ = slices.load_scan(scan_path)
    mask_path = make_mask(tmp_path, (2, 3, 4), image.affine)

    data = slices.load_mask(mask_path, reference=image)
    assert (data.shape == (2, 3, 4))
    assert (data[0, 0, 0] == 1.0)


def test_load_mask_rejects_shape_mismatch(scan_path: Path, tmp_path: Path) -> None:
    image, _ = slices.load_scan(scan_path)
    mask_path = make_mask(tmp_path, (2, 3, 5), image.affine)

    with pytest.raises(ValueError, match="Shape mismatch"):
        slices.load_mask(mask_path, reference=image)


def test_load_mask_rejects_non_binary_labels(scan_path: Path, tmp_path: Path) -> None:
    image, _ = slices.load_scan(scan_path)
    path = tmp_path / "labels.nii.gz"
    data = np.zeros((2, 3, 4), dtype=np.uint8)
    data[0, 0, 0] = 2
    nib.save(nib.Nifti1Image(data, image.affine), path)

    with pytest.raises(ValueError, match="binary with labels 0 and 1"):
        slices.load_mask(path, reference=image)


def test_load_mask_rejects_missing_file(scan_path: Path, tmp_path: Path) -> None:
    image, _ = slices.load_scan(scan_path)

    with pytest.raises(ValueError, match="does not exist"):
        slices.load_mask(tmp_path / "missing.nii.gz", reference=image)
