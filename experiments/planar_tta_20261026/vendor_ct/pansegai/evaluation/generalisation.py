"""Direction-safe per-case generalisation-gap helpers."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

HIGHER_IS_BETTER = {"dice", "nsd"}
LOWER_IS_BETTER = {"hd95"}


def performance_deterioration(in_domain: float, external: float, metric: str) -> float:
    """Return a positive value only when external-domain performance is worse."""
    key = metric.lower()
    if key in HIGHER_IS_BETTER:
        return in_domain - external
    if key in LOWER_IS_BETTER:
        return external - in_domain
    raise ValueError(f"Unknown metric direction: {metric}")


def per_case_deteriorations(in_domain: Iterable[float], external: Iterable[float], metric: str) -> list[float]:
    internal, held_out = list(in_domain), list(external)
    if len(internal) != len(held_out):
        raise ValueError("Paired per-case inputs must have equal length")
    return [performance_deterioration(a, b, metric) for a, b in zip(internal, held_out)]


def dice_per_case(prediction: np.ndarray, reference: np.ndarray) -> float:
    """Binary Dice for one case; two empty masks are defined as perfect overlap."""
    prediction, reference = np.asarray(prediction, dtype=bool), np.asarray(reference, dtype=bool)
    total = int(prediction.sum() + reference.sum())
    return 1.0 if total == 0 else 2.0 * int(np.count_nonzero(prediction & reference)) / total


def hd95_mm(prediction: np.ndarray, reference: np.ndarray, spacing_mm: tuple[float, float, float]) -> float:
    """Symmetric 95th-percentile Hausdorff distance for one case, in millimetres."""
    prediction, reference = np.asarray(prediction, dtype=bool), np.asarray(reference, dtype=bool)
    if not prediction.any() and not reference.any(): return 0.0
    if not prediction.any() or not reference.any(): return float("inf")
    pred_surface = prediction ^ binary_erosion(prediction)
    ref_surface = reference ^ binary_erosion(reference)
    pred_to_ref = distance_transform_edt(~ref_surface, sampling=spacing_mm)[pred_surface]
    ref_to_pred = distance_transform_edt(~pred_surface, sampling=spacing_mm)[ref_surface]
    return float(np.percentile(np.concatenate((pred_to_ref, ref_to_pred)), 95))
