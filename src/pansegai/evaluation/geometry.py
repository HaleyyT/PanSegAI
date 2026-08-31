"""Spatial geometry validation for medical images and segmentation masks."""

from __future__ import annotations

import nibabel as nib
import numpy as np


def validate_nifti_geometry(prediction: nib.Nifti1Image, reference: nib.Nifti1Image, *, atol: float = 1e-5,) -> None:
    """Validate that prediction and reference occupy the same spatial grid.

    Checks:
        -array shape
        - voxel spacing
        - anatomical orientation
        - affine transformation

    Raises:
        ValueError: If any geometry property does not match.
    """
    if (prediction.shape != reference.shape):
        raise ValueError(f"Shape mismatch: prediction={prediction.shape}, reference={reference.shape}")

    prediction_spacing = np.asarray(prediction.header.get_zooms()[:3], dtype=float,)
    reference_spacing = np.asarray(reference.header.get_zooms()[:3], dtype=float,)

    if not np.allclose(prediction_spacing, reference_spacing, atol=atol, rtol=0.0,):
        raise ValueError("Voxel spacing mismatch: " f"prediction={tuple(prediction_spacing)}, " f"reference={tuple(reference_spacing)}")

    prediction_orientation = nib.aff2axcodes(prediction.affine)
    reference_orientation = nib.aff2axcodes(reference.affine)

    if (prediction_orientation != reference_orientation):
        raise ValueError("Orientation mismatch: " f"prediction={prediction_orientation}, " f"reference={reference_orientation}")

    if not np.allclose(prediction.affine, reference.affine, atol=atol, rtol=0.0,):
        raise ValueError("Affine mismatch between prediction and reference")