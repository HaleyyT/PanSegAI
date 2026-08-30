"""Tests for NifTI geometry validation."""

import nibabel as nib
import numpy as np
import pytest

from pansegai.evaluation.geometry import validate_nifti_geometry


def make_nifti(shape: tuple[int, int, int] = (4, 4, 4), affine: np.ndarray | None = None,) -> nib.Nifti1Image:
    if affine is None:
        affine = np.eye(4)

    data = np.zeros(shape, dtype=np.uint8)
    return nib.Nifti1Image(data, affine)


def test_matching_geometry_passes() -> None:
    prediction = make_nifti()
    reference = make_nifti()

    validate_nifti_geometry(prediction, reference)


def test_shape_mismatch_raises_error() -> None:
    prediction = make_nifti(shape=(4, 4, 4))
    reference = make_nifti(shape=(5, 4, 4))

    with pytest.raises(ValueError, match="Shape mismatch"):
        validate_nifti_geometry(prediction, reference)


def test_spacing_mismatch_raises_error() -> None:
    prediction_affine = np.diag([1.0, 1.0, 2.0, 1.0])
    reference_affine = np.diag([1.0, 1.0, 3.0, 1.0])

    prediction = make_nifti(affine=prediction_affine)
    reference = make_nifti(affine=reference_affine)

    with pytest.raises(ValueError, match="Voxel spacing mismatch"):
        validate_nifti_geometry(prediction, reference)


def test_orientation_mismatch_raises_error() -> None:
    prediction = make_nifti(affine=np.eye(4))

    reference_affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    reference = make_nifti(affine=reference_affine)

    with pytest.raises(ValueError, match="Orientation mismatch"):
        validate_nifti_geometry(prediction, reference)


def test_affine_mismatch_raises_error() -> None:
    prediction = make_nifti(affine=np.eye(4))

    reference_affine = np.eye(4)
    reference_affine[0, 3] = 10.0
    reference = make_nifti(affine=reference_affine)

    with pytest.raises(ValueError, match="Affine mismatch"):
        validate_nifti_geometry(prediction, reference)