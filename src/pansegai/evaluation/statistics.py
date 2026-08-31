"""Patient-level statistical summaries used by the shared evaluator."""
from __future__ import annotations

from typing import Iterable

import numpy as np


def distribution_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    """Summarise finite per-case values; never silently claim missing values vanished."""
    raw = np.asarray(list(values), dtype=float)
    finite = raw[np.isfinite(raw)]
    result: dict[str, float | int | None] = {"n_total": int(raw.size), "n_finite": int(finite.size), "n_undefined": int(raw.size - finite.size)}
    if not finite.size:
        return result | {key: None for key in ("mean", "median", "std", "q1", "q3", "iqr", "min", "max")}
    q1, q3 = np.percentile(finite, [25, 75])
    return result | {"mean": float(np.mean(finite)), "median": float(np.median(finite)), "std": float(np.std(finite, ddof=0)), "q1": float(q1), "q3": float(q3), "iqr": float(q3-q1), "min": float(np.min(finite)), "max": float(np.max(finite))}


def bootstrap_ci(values: Iterable[float], statistic: str, *, resamples: int = 2000, seed: int = 20260831, confidence_level: float = 0.95) -> dict[str, float | int | str | None]:
    """Deterministic case-level bootstrap CI; non-finite cases stay accounted for upstream."""
    data = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if statistic not in {"mean", "median"}: raise ValueError("statistic must be mean or median")
    if not 0 < confidence_level < 1 or resamples < 1: raise ValueError("invalid bootstrap configuration")
    result: dict[str, float | int | str | None] = {"statistic": statistic, "n_cases": int(data.size), "resamples": resamples, "seed": seed, "confidence_level": confidence_level}
    if not data.size: return result | {"lower": None, "upper": None}
    rng = np.random.default_rng(seed)
    samples = data[rng.integers(0, data.size, size=(resamples, data.size))]
    estimates = np.mean(samples, axis=1) if statistic == "mean" else np.median(samples, axis=1)
    alpha = (1-confidence_level)/2
    return result | {"lower": float(np.quantile(estimates, alpha)), "upper": float(np.quantile(estimates, 1-alpha))}
