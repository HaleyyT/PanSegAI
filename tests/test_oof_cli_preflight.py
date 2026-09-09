"""OOF input errors must be rejected before the scorer can access volumes."""
import csv
import sys
from unittest.mock import Mock

import pytest

from pansegai.evaluation import evaluate
from pansegai.evaluation.evaluator import OOFValidationError, aggregate_oof_results


def row(case_id, role="development", fold="0", unit=None):
    return dict(case_id=case_id, role=role, cv_fold=fold,
                prediction_fold=fold, split_unit_id=unit or case_id)


def setup_cli(tmp_path, monkeypatch, predictions, split):
    for name, rows in (("predictions.csv", predictions), ("split.csv", split)):
        with (tmp_path / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row("a")))
            writer.writeheader()
            writer.writerows(rows)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--predictions", str(tmp_path),
        "--ground-truth", str(tmp_path), "--manifest", str(tmp_path / "predictions.csv"),
        "--output", str(tmp_path / "output"), "--model", "test",
        "--prediction-run-id", "test", "--target-name", "test", "--split-version", "test",
        "--oof-split-manifest", str(tmp_path / "split.csv")])
    monkeypatch.setattr(evaluate, "load_json", lambda _: {
        "evaluation_version": "test", "geometry": {"affine_tolerance": 1e-5},
        "statistics": {"bootstrap_resamples": 10, "bootstrap_seed": 1, "confidence_level": .95}})
    monkeypatch.setattr(evaluate, "load_target_mapping", lambda *_: {0: 0, 1: 1})
    scorer = Mock(return_value=predictions)
    writer = Mock()
    monkeypatch.setattr(evaluate, "evaluate_manifest", scorer)
    monkeypatch.setattr(evaluate, "write_evaluation_run", writer)
    return scorer, writer


@pytest.mark.parametrize("predictions,split,reason", [
    ([row("a"), row("locked", "internal_test", "")],
     [row("a"), row("locked", "internal_test", "")], "UNEXPECTED_OOF_CASE"),
    ([row("a"), row("external", "external_test", "")],
     [row("a"), row("external", "external_test", "")], "UNEXPECTED_OOF_CASE"),
    ([row("a", fold="1")], [row("a")], "WRONG_OOF_FOLD"),
    ([row("a"), row("a")], [row("a")], "DUPLICATE_OOF_RESULT"),
    ([], [row("a")], "MISSING_OOF_CASE"),
    ([row("a", unit="shared")],
     [row("a", unit="shared"), row("locked", "internal_test", "", "shared")],
     "SPLIT_UNIT_LEAKAGE"),
    ([], [row("locked", "internal_test", "")], "at least one development case"),
])
def test_invalid_oof_inputs_never_reach_scorer(tmp_path, monkeypatch, predictions, split, reason):
    scorer, writer = setup_cli(tmp_path, monkeypatch, predictions, split)
    with pytest.raises(OOFValidationError, match=reason):
        evaluate.main()
    scorer.assert_not_called()
    writer.assert_not_called()


def test_valid_oof_input_is_scored_and_written(tmp_path, monkeypatch):
    scorer, writer = setup_cli(tmp_path, monkeypatch, [row("a")], [row("a")])
    assert evaluate.main() == 0
    scorer.assert_called_once()
    assert writer.call_args.kwargs["oof_validation"]["expected_development_case_count"] == 1


def test_result_validation_still_rejects_extra_predictions(tmp_path, monkeypatch):
    scorer, writer = setup_cli(tmp_path, monkeypatch, [row("a")], [row("a")])
    scorer.return_value = [row("a"), row("extra")]
    with pytest.raises(OOFValidationError, match="UNEXPECTED_OOF_CASE"):
        evaluate.main()
    writer.assert_not_called()


def test_aggregate_rejects_zero_development_population():
    with pytest.raises(OOFValidationError, match="at least one development case"):
        aggregate_oof_results([], [row("locked", "internal_test", "")])
