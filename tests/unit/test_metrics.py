"""Tests for segmentation evaluation metrics."""

import numpy as np
import pytest

from pansegai.evaluation.metrics import dice_score


def test_dice_perfect_overlap() -> None:
    mask = np.array([[0, 1], [1, 0],])

    assert (dice_score(mask, mask) == 1.0)


def test_dice_no_overlap() -> None:
    prediction = np.array([[1, 0], [0, 0],])
    reference = np.array([[0, 0], [0, 1],])

    assert (dice_score(prediction, reference) == 0.0)


def test_dice_partial_overlap() -> None:
    prediction = np.array([[1, 1], [0, 0],])
    reference = np.array([[0, 1], [1, 0],])

    assert (dice_score(prediction, reference) == pytest.approx(0.5))


def test_dice_both_masks_empty() -> None:
    prediction = np.zeros((2, 2))
    reference = np.zeros((2, 2))

    assert (dice_score(prediction, reference) == 1.0)


def test_dice_only_prediction_empty() -> None:
    prediction = np.zeros((2, 2))
    reference = np.array([[0, 1], [0, 0],])

    assert (dice_score(prediction, reference) == 0.0)


def test_dice_different_shapes_raises_error() -> None:
    prediction = np.zeros((2, 2))
    reference = np.zeros((3, 3))

    with pytest.raises(ValueError, match="same shape"):
        dice_score(prediction, reference)