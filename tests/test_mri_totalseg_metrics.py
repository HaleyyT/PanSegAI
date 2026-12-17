import numpy as np
import pytest
from pansegai.evaluation.mri_totalseg_metrics import binary_metrics


def test_identical():
    a = np.zeros((5, 5, 5)); a[2, 2, 2] = 1
    result = binary_metrics(a, a, np.eye(4), np.eye(4))
    assert result["dice"] == 1 and result["hd95_mm"] == 0


def test_world_distance_uses_both_affines():
    a = np.zeros((5, 5, 5)); a[2, 2, 2] = 1
    affine = np.eye(4); affine[0, 3] = 3
    assert binary_metrics(a, a, np.eye(4), affine)["hd95_mm"] == 3


def test_empty_prediction_is_not_dropped():
    a = np.zeros((5, 5, 5)); a[2, 2, 2] = 1
    result = binary_metrics(a * 0, a, np.eye(4), np.eye(4))
    assert result["dice"] == 0 and result["hd95_mm"] is None
    assert result["segmentation_state"] == "EMPTY_PREDICTION"


@pytest.mark.parametrize("value", [2, -1, np.nan])
def test_bad_labels_rejected(value):
    a = np.zeros((2, 2, 2)); a[0, 0, 0] = value
    with pytest.raises(ValueError): binary_metrics(a, a, np.eye(4), np.eye(4))
