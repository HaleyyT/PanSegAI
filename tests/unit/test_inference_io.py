"""Tests for inference input validation and output protection."""

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pansegai.inference.io import load_ct_image, normalise_binary_mask, validate_output_paths


@pytest.fixture
def ct_path(tmp_path: Path) -> Path:
    path = tmp_path / "ct.nii.gz"
    data = np.zeros((4, 5, 6), dtype=np.int16)
    affine = np.diag([-0.8, 0.8, 2.5, 1.0])
    nib.save(nib.Nifti1Image(data, affine), path)
    return path


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_valid_input_and_output_paths(ct_path: Path, tmp_path: Path, suffix: str) -> None:
    image = load_ct_image(ct_path)
    assert (image.shape == (4, 5, 6))
    np.testing.assert_allclose(image.affine, np.diag([-0.8, 0.8, 2.5, 1.0]), atol=1e-6)

    output = tmp_path / f"pancreas{suffix}"
    mask, metadata = validate_output_paths(ct_path, output)

    assert (mask == output)
    assert (metadata == tmp_path / "pancreas.json")
    assert not mask.exists()
    assert not metadata.exists()


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 6, 1)])
def test_rejects_non_3d_input(tmp_path: Path, shape: tuple[int, ...]) -> None:
    path = tmp_path / "invalid.nii"
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.int16), np.eye(4)), path)

    with pytest.raises(ValueError, match="non-empty 3D"):
        load_ct_image(path)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_nonfinite_voxels(tmp_path: Path, value: float) -> None:
    path = tmp_path / "invalid.nii"
    data = np.zeros((4, 5, 6), dtype=np.float32)
    data[0, 0, 0] = value
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)

    with pytest.raises(ValueError, match="NaN or infinite"):
        load_ct_image(path)


@pytest.mark.parametrize(("contents", "message"), [(None, "does not exist"), (b"not a NIfTI file", "Could not read input image"),],)
def test_rejects_missing_or_unreadable_input(tmp_path: Path, contents: bytes | None, message: str) -> None:
    path = tmp_path / "invalid.nii"

    if contents is not None:
        path.write_bytes(contents)

    with pytest.raises(ValueError, match=message):
        load_ct_image(path)


@pytest.mark.parametrize(("contents", "message"), [(None, "does not exist"), (b"not a NIfTI file", "Could not read input image"),],)
def test_rejects_missing_or_unreadable_input(tmp_path: Path, contents: bytes | None, message: str) -> None:
    path = tmp_path / "invalid.nii"

    if contents is not None:
        path.write_bytes(contents)

    with pytest.raises(ValueError, match=message):
        load_ct_image(path)


def test_rejects_truncated_voxel_data(tmp_path: Path) -> None:
    path = tmp_path / "truncated.nii"
    data = np.zeros((4, 5, 6), dtype=np.int16)
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    path.write_bytes(path.read_bytes()[:-16])

    with pytest.raises(ValueError, match="Could not read input voxels"):
        load_ct_image(path)


def test_rejects_singular_affine(tmp_path: Path) -> None:
    path = tmp_path / "invalid_affine.nii"
    image = nib.Nifti1Image(np.zeros((4, 5, 6), dtype=np.int16), np.eye(4))
    affine = np.eye(4)
    affine[2, 2] = 0.0
    image.set_sform(affine, code=1)
    nib.save(image, path)

    with pytest.raises(ValueError, match="invertible"):
        load_ct_image(path)


@pytest.mark.parametrize("filename", ["pancreas.nii.gz", "pancreas.json"])
def test_existing_outputs_require_explicit_overwrite(ct_path: Path, tmp_path: Path, filename: str) -> None:
    existing = tmp_path / filename
    existing.write_bytes(b"existing output")
    output = tmp_path / "pancreas.nii.gz"

    with pytest.raises(ValueError, match="use --overwrite"):
        validate_output_paths(ct_path, output)

    validate_output_paths(ct_path, output, overwrite=True)
    assert (existing.read_bytes() == b"existing output")


@pytest.mark.parametrize("alias", ["same_path", "hardlink", "symlink"])
def test_overwrite_cannot_replace_input(ct_path: Path, tmp_path: Path, alias: str, make_directory_alias) -> None:
    original = ct_path.read_bytes()
    output = ct_path if (alias == "same_path") else tmp_path / "pancreas.nii.gz"

    if (alias == "hardlink"):
        output.hardlink_to(ct_path)

    elif (alias == "symlink"):
        alias_folder = make_directory_alias(tmp_path / 'input-directory-alias', ct_path.parent)
        output = alias_folder / ct_path.name

    with pytest.raises(ValueError, match="input scan|symbolic link"):
        validate_output_paths(ct_path, output, overwrite=True)

    assert (ct_path.read_bytes() == original)


@pytest.mark.parametrize(("filename", "message"), [("pancreas.txt", "Output must be"), ("missing/pancreas.nii.gz", "Create the output directory"),],)
def test_rejects_invalid_output_paths(ct_path: Path, tmp_path: Path, filename: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_output_paths(ct_path, tmp_path / filename)


def test_normalise_binary_mask_on_reference_grid(ct_path: Path) -> None:
    reference = load_ct_image(ct_path)
    data = np.zeros(reference.shape, dtype=np.float32)
    data[1, 2, 3] = 1.0
    prediction = nib.Nifti1Image(data, reference.affine)

    mask = normalise_binary_mask(prediction, reference)

    assert (mask.shape == reference.shape)
    assert (mask.get_data_dtype() == np.dtype(np.uint8))
    assert isinstance(mask.dataobj, np.ndarray)
    np.testing.assert_allclose(mask.affine, reference.affine)
    np.testing.assert_array_equal(np.unique(np.asanyarray(mask.dataobj)), np.array([0, 1], dtype=np.uint8),)


@pytest.mark.parametrize(("value", "message"), [(-1.0, "binary"), (0.5, "binary"), (np.nan, "finite"),],)
def test_rejects_invalid_prediction_labels(ct_path: Path, value: float, message: str,) -> None:
    reference = load_ct_image(ct_path)
    data = np.zeros(reference.shape, dtype=np.float32)
    data[0, 0, 0] = value
    prediction = nib.Nifti1Image(data, reference.affine)

    with pytest.raises(ValueError, match=message):
        normalise_binary_mask(prediction, reference)


def test_rejects_prediction_on_different_grid(ct_path: Path) -> None:
    reference = load_ct_image(ct_path)
    prediction = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), reference.affine,)

    with pytest.raises(ValueError, match="Shape mismatch"):
        normalise_binary_mask(prediction, reference)
