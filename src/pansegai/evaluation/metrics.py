"""Segmentation evaluation metrics."""

from __future__ import annotations

import numpy as np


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
