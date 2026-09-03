"""Same-patient paired model-comparison helpers."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .statistics import bootstrap_ci, distribution_summary


def paired_comparison(model_a: Iterable[dict[str, Any]], model_b: Iterable[dict[str, Any]], metric: str, *, bootstrap_resamples: int = 2000, bootstrap_seed: int = 20260831) -> dict[str, Any]:
    """Compare models only on common successfully measured patients.

    Positive deltas always mean that model B improved over model A: B-A for
    Dice and A-B for HD95.
    """
    key = metric.lower(); column = "hd95_mm" if key == "hd95" else key
    if key not in {"dice", "hd95"}: raise ValueError("paired comparison supports dice or hd95")
    a_rows, b_rows = list(model_a), list(model_b)
    a = {str(row["case_id"]): row for row in a_rows}; b = {str(row["case_id"]): row for row in b_rows}
    if len(a) != len(a_rows) or len(b) != len(b_rows): raise ValueError("duplicate case IDs are not permitted")
    expected = sorted(set(a) | set(b)); deltas = []; excluded: dict[str, int] = {}
    for case_id in expected:
        if case_id not in a or case_id not in b:
            excluded["UNMATCHED_CASE"] = excluded.get("UNMATCHED_CASE", 0)+1; continue
        av, bv = a[case_id].get(column), b[case_id].get(column)
        try: av, bv = float(av), float(bv)
        except (TypeError, ValueError):
            excluded["UNDEFINED_METRIC"] = excluded.get("UNDEFINED_METRIC", 0)+1; continue
        if not np.isfinite(av) or not np.isfinite(bv):
            excluded["UNDEFINED_METRIC"] = excluded.get("UNDEFINED_METRIC", 0)+1; continue
        deltas.append((bv-av) if key == "dice" else (av-bv))
    return {"metric": key, "delta_definition": "model_b - model_a" if key == "dice" else "model_a - model_b", "expected_paired_cases": len(expected), "valid_paired_cases": len(deltas), "excluded_paired_cases": len(expected)-len(deltas), "excluded_reason_counts": excluded, "summary": distribution_summary(deltas), "bootstrap_ci_mean": bootstrap_ci(deltas, "mean", resamples=bootstrap_resamples, seed=bootstrap_seed), "bootstrap_ci_median": bootstrap_ci(deltas, "median", resamples=bootstrap_resamples, seed=bootstrap_seed)}
