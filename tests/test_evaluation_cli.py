"""CLI regression tests for OOF membership preflight."""
from __future__ import annotations

import csv
import json
import sys

import pytest

from pansegai.evaluation import evaluate as evaluate_cli
from pansegai.evaluation.evaluator import OOFValidationError


def _write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "role", "cv_fold", "split_unit_id", "prediction_fold"])
        writer.writeheader(); writer.writerows(rows)


def test_cli_rejects_invalid_oof_membership_without_invoking_scorer(tmp_path, monkeypatch):
    """A locked case must fail CSV preflight before any NIfTI can be opened."""
    submitted, split = tmp_path / "submitted.csv", tmp_path / "split.csv"
    _write_csv(submitted, [{"case_id": "locked", "role": "internal_test", "cv_fold": "", "split_unit_id": "CASE::locked", "prediction_fold": ""}])
    _write_csv(split, [
        {"case_id": "a", "role": "development", "cv_fold": "0", "split_unit_id": "CASE::a", "prediction_fold": ""},
        {"case_id": "locked", "role": "internal_test", "cv_fold": "", "split_unit_id": "CASE::locked", "prediction_fold": ""},
    ])
    config = tmp_path / "evaluation.json"
    config.write_text(json.dumps({"evaluation_version": "test", "geometry": {"affine_tolerance": 1e-5}, "statistics": {"bootstrap_resamples": 2, "bootstrap_seed": 1, "confidence_level": 0.95}}))
    invoked = False

    def scorer(*args, **kwargs):
        nonlocal invoked
        invoked = True
        raise AssertionError("The scorer must not run for invalid OOF membership")

    monkeypatch.setattr(evaluate_cli, "evaluate_manifest", scorer)
    monkeypatch.setattr(sys, "argv", [
        "pansegai-evaluate", "--predictions", str(tmp_path / "pred"), "--ground-truth", str(tmp_path / "truth"),
        "--manifest", str(submitted), "--output", str(tmp_path / "out"), "--model", "test",
        "--prediction-run-id", "run", "--target-name", "unused", "--split-version", "candidate",
        "--evaluation-config", str(config), "--oof-split-manifest", str(split),
    ])
    with pytest.raises(OOFValidationError, match="UNEXPECTED_OOF_CASE: locked has role internal_test"):
        evaluate_cli.main()
    assert not invoked
