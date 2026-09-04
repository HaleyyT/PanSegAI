"""Segmentation evaluation metrics.

EVAL-02 summary
----------------
This section adds false-positive (FP) volume for binary pancreas masks.  It
reports the volume of voxels predicted as pancreas when the reference is
background, in physical units rather than a voxel count.  Using NIfTI spacing
matters because one voxel can represent a different volume in each scan.

The helper is deliberately model-independent: it only measures supplied masks
and never crops, resamples, post-processes, or changes the source data.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# EVAL-02: false-positive volume in physical image units
# ---------------------------------------------------------------------------
def false_positive_volume_mm3(
    prediction: np.ndarray,
    reference: np.ndarray,
    spacing_mm: tuple[float, float, float] | list[float] | np.ndarray,
) -> float:
    """Return binary false-positive volume in cubic millimetres.

    A false positive is a voxel that is foreground in ``prediction`` and
    background in ``reference``.  The NIfTI spatial spacing is multiplied to
    convert that count to mm3; callers may divide by 1000 to present mL.

    Raises:
        ValueError: if mask shapes differ, masks are not 3D, or spacing is not
            three finite positive values.
    """
    prediction_mask = np.asarray(prediction, dtype=bool)
    reference_mask = np.asarray(reference, dtype=bool)
    voxel_spacing = np.asarray(spacing_mm, dtype=float)

    if prediction_mask.shape != reference_mask.shape:
        raise ValueError("Prediction and reference masks must have the same shape")
    if prediction_mask.ndim != 3:
        raise ValueError("False-positive volume requires 3D masks")
    if voxel_spacing.shape != (3,) or not np.all(np.isfinite(voxel_spacing)) or not np.all(voxel_spacing > 0):
        raise ValueError("spacing_mm must contain three finite positive values")

    # This is intentionally a boolean comparison: labels were validated and
    # mapped to the approved binary target before this metric is called.
    false_positive_voxels = int(np.logical_and(prediction_mask, ~reference_mask).sum())
    return float(false_positive_voxels * np.prod(voxel_spacing))


def dice_score(prediction: np.ndarray, reference: np.ndarray) -> float:
    """Compute the Dice similarity coefficient for two binary masks.

    Both inputs are interpreted as binary masks, where any non-zero value is foreground.

    Returns:
        1.0 if both masks are empty.
        0.0 if only one mask is empty.
        Otherwise, the Dice similarity coefficient in [0, 1].

    Raises:
        ValueError: If the input masks have different shapes.
    """
    if (prediction.shape != reference.shape):
        raise ValueError("Prediction and reference masks must have been the same shape: " f"{prediction.shape} != {reference.shape}")

    prediction_mask = np.asarray(prediction, dtype=bool)
    reference_mask = np.asarray(reference, dtype=bool)

    prediction_size = int(prediction_mask.sum())
    reference_size = int(reference_mask.sum())

    denominator = prediction_size + reference_size

    if (denominator == 0):
        return 1.0

    intersection = int(np.logical_and(prediction_mask, reference_mask).sum())

    return (2.0 * intersection) / denominator
