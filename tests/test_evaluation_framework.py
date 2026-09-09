import csv
import json

import nibabel as nib
import numpy as np
import pytest

from pansegai.evaluation.comparison import paired_comparison
from pansegai.evaluation.evaluator import (
    OOFValidationError, _validate_geometry, aggregate_oof_results, evaluate_manifest,
    join_audit_metadata, summarise_results, validate_oof_manifest_membership,
    write_evaluation_run,
)
from pansegai.evaluation.generalisation import dice_per_case, hd95_mm
from pansegai.evaluation.metrics import false_positive_volume_mm3
from pansegai.evaluation.statistics import bootstrap_ci, distribution_summary


MAPPING = {0: 0, 1: 1}
PROVENANCE = {"model_name": "test", "model_version": "v1", "prediction_run_id": "run", "target_mapping_version": "PENDING", "split_version": "provisional", "evaluation_version": "evaluation_v1", "checkpoint_id": "", "git_commit": ""}


# ---------------------------------------------------------------------------
# EVAL-01 implementation verification: metrics, error handling, provenance,
# audit linkage, and deterministic behaviour of the shared evaluator.
# ---------------------------------------------------------------------------
def save(path, data, affine=np.eye(4)):
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.uint8), affine), path)


def record(case_id):
    return {"case_id": case_id, "dataset": "MSD_Task07", "domain": "MSKCC", "modality": "CT"}


def test_dice_partial_overlap_and_empty_conventions():
    a = np.zeros((3, 3, 3), bool); b = np.zeros_like(a); a[0, 0, :2] = True; b[0, 0, 1:] = True
    assert dice_per_case(a, b) == pytest.approx(0.5)
    assert dice_per_case(np.zeros_like(a), np.zeros_like(a)) == 1.0


def test_hd95_is_physical_for_isotropic_and_anisotropic_axes():
    reference = np.zeros((9, 9, 9), bool); reference[3:6, 3:6, 3:6] = True
    x_shift, z_shift = np.zeros_like(reference), np.zeros_like(reference)
    x_shift[4:7, 3:6, 3:6] = True; z_shift[3:6, 3:6, 4:7] = True
    assert hd95_mm(reference, reference, (1, 1, 5)) == 0.0
    assert hd95_mm(x_shift, reference, (1, 1, 5)) == pytest.approx(1.0)
    assert hd95_mm(z_shift, reference, (1, 1, 5)) == pytest.approx(5.0)


def test_case_accounting_reports_missing_extra_geometry_and_empty(tmp_path):
    pred, ref = tmp_path / "pred", tmp_path / "ref"; pred.mkdir(); ref.mkdir()
    shape = (4, 4, 4); save(ref / "ok.nii.gz", np.zeros(shape)); save(pred / "ok.nii.gz", np.zeros(shape))
    save(ref / "mismatch.nii.gz", np.zeros(shape)); save(pred / "mismatch.nii.gz", np.zeros((3, 4, 4)))
    save(ref / "missing.nii.gz", np.zeros(shape)); save(pred / "extra.nii.gz", np.zeros(shape))
    results = evaluate_manifest([record("ok"), record("mismatch"), record("missing")], predictions_dir=pred, references_dir=ref, mapping=MAPPING, provenance=PROVENANCE)
    by_case = {row["case_id"]: row for row in results}
    assert by_case["ok"]["evaluation_status"] == "SUCCESS" and by_case["ok"]["failure_reason"] == "BOTH_EMPTY"
    assert by_case["mismatch"]["evaluation_status"] == "GEOMETRY_MISMATCH"
    assert by_case["missing"]["evaluation_status"] == "MISSING_PREDICTION"
    assert by_case["extra"]["evaluation_status"] == "EXTRA_PREDICTION"
    summary = summarise_results(results, bootstrap_resamples=20)
    assert summary["expected_case_count"] == 3 and summary["extra_prediction_count"] == 1


def test_duplicate_prediction_path_is_rejected(tmp_path):
    pred, ref = tmp_path / "pred", tmp_path / "ref"; pred.mkdir(); ref.mkdir(); shape = (3, 3, 3)
    save(pred / "shared.nii.gz", np.zeros(shape)); save(ref / "a.nii.gz", np.zeros(shape)); save(ref / "b.nii.gz", np.zeros(shape))
    rows = [record("a") | {"prediction_path": str(pred / "shared.nii.gz")}, record("b") | {"prediction_path": str(pred / "shared.nii.gz")}]
    with pytest.raises(ValueError, match="same prediction"):
        evaluate_manifest(rows, predictions_dir=pred, references_dir=ref, mapping=MAPPING, provenance=PROVENANCE)


def test_affine_invalid_labels_and_one_empty_are_not_silently_repaired(tmp_path):
    pred, ref = tmp_path / "pred", tmp_path / "ref"; pred.mkdir(); ref.mkdir(); shape = (3, 3, 3)
    affine = np.eye(4); affine[0, 3] = 1; save(ref / "affine.nii.gz", np.zeros(shape)); save(pred / "affine.nii.gz", np.zeros(shape), affine)
    save(ref / "labels.nii.gz", np.zeros(shape)); save(pred / "labels.nii.gz", np.full(shape, 2))
    foreground = np.zeros(shape); foreground[1, 1, 1] = 1; save(ref / "empty_pred.nii.gz", foreground); save(pred / "empty_pred.nii.gz", np.zeros(shape))
    rows = evaluate_manifest([record("affine"), record("labels"), record("empty_pred")], predictions_dir=pred, references_dir=ref, mapping=MAPPING, provenance=PROVENANCE)
    by_case = {row["case_id"]: row for row in rows}
    assert by_case["affine"]["evaluation_status"] == "GEOMETRY_MISMATCH"
    assert by_case["labels"]["evaluation_status"] == "INVALID_LABEL"
    assert by_case["empty_pred"]["evaluation_status"] == "EMPTY_PREDICTION" and np.isnan(by_case["empty_pred"]["hd95_mm"])


# ---------------------------------------------------------------------------
# EVAL-02 verification: physical FP volume and leakage-safe OOF accounting.
# ---------------------------------------------------------------------------
def test_false_positive_volume_uses_physical_spacing_and_is_written(tmp_path):
    pred, ref = tmp_path / "pred", tmp_path / "ref"; pred.mkdir(); ref.mkdir()
    prediction = np.zeros((3, 3, 3)); prediction[0, 0, 0] = 1; prediction[0, 0, 1] = 1
    reference = np.zeros((3, 3, 3)); reference[0, 0, 1] = 1
    # One false-positive voxel at 1 x 2 x 5 mm equals 10 mm3, not one voxel.
    assert false_positive_volume_mm3(prediction, reference, (1, 2, 5)) == pytest.approx(10.0)
    affine = np.diag([1, 2, 5, 1]); save(pred / "case.nii.gz", prediction, affine); save(ref / "case.nii.gz", reference, affine)
    row = evaluate_manifest([record("case")], predictions_dir=pred, references_dir=ref, mapping=MAPPING, provenance=PROVENANCE)[0]
    assert row["false_positive_volume_mm3"] == pytest.approx(10.0)
    assert row["false_positive_volume_ml"] == pytest.approx(0.01)
    summary = summarise_results([row], bootstrap_resamples=20)
    group = summary["groups"]["MSD_Task07|MSKCC|CT"]
    assert group["false_positive_volume_mm3"]["mean"] == pytest.approx(10.0)


def _split_row(case_id, role="development", cv_fold="0", unit=None):
    return {"case_id": case_id, "role": role, "cv_fold": cv_fold if role == "development" else "", "split_unit_id": unit or f"CASE::{case_id}"}


def _oof_result(case_id, prediction_fold="0", *, cv_fold=None, unit=None, **extra):
    """Build a traceable OOF row; production rows come from evaluate_manifest."""
    return {"case_id": case_id, "prediction_fold": prediction_fold, "role": "development", "cv_fold": prediction_fold if cv_fold is None else cv_fold, "split_unit_id": unit or f"CASE::{case_id}", **extra}


def test_oof_aggregation_requires_exact_development_membership_and_correct_fold():
    split = [_split_row("a", cv_fold="0"), _split_row("b", cv_fold="1"), _split_row("locked", role="internal_test")]
    results, audit = aggregate_oof_results([_oof_result("b", "1"), _oof_result("a", "0")], split)
    assert [row["case_id"] for row in results] == ["a", "b"]
    assert audit["status"] == "PASS" and audit["prediction_fold_case_counts"] == {"0": 1, "1": 1}

    with pytest.raises(OOFValidationError, match="MISSING_OOF_CASE: b"):
        aggregate_oof_results([_oof_result("a", "0")], split)
    with pytest.raises(OOFValidationError, match="DUPLICATE_OOF_RESULT: a"):
        aggregate_oof_results([_oof_result("a", "0"), _oof_result("a", "0"), _oof_result("b", "1")], split)
    with pytest.raises(OOFValidationError, match="UNEXPECTED_OOF_CASE: locked has role internal_test"):
        aggregate_oof_results([_oof_result("a", "0"), _oof_result("b", "1"), _oof_result("locked", "")], split)
    with pytest.raises(OOFValidationError, match="WRONG_OOF_FOLD: b submitted 0, expected 1"):
        aggregate_oof_results([_oof_result("a", "0"), _oof_result("b", "0", cv_fold="1")], split)


def test_oof_aggregation_rejects_split_unit_leakage_and_manifest_mismatch():
    split = [_split_row("a", cv_fold="0", unit="DUP"), _split_row("b", cv_fold="1", unit="DUP")]
    with pytest.raises(OOFValidationError, match="SPLIT_UNIT_LEAKAGE: DUP"):
        aggregate_oof_results([_oof_result("a", "0"), _oof_result("b", "1")], split)
    split = [_split_row("a", cv_fold="0")]
    with pytest.raises(OOFValidationError, match="RESULT_MANIFEST_MISMATCH: a role=internal_test, expected development"):
        aggregate_oof_results([_oof_result("a", "0", role="internal_test")], split)


def test_oof_rejects_a_split_manifest_without_development_cases():
    split = [_split_row("locked", role="internal_test")]
    with pytest.raises(OOFValidationError, match="no development cases"):
        aggregate_oof_results([], split)


def test_oof_manifest_preflight_rejects_locked_case_before_scoring():
    split = [_split_row("a", cv_fold="0"), _split_row("locked", role="internal_test")]
    submitted = [_oof_result("locked", "", role="internal_test", cv_fold="", unit="CASE::locked")]
    with pytest.raises(OOFValidationError, match="UNEXPECTED_OOF_CASE: locked has role internal_test"):
        validate_oof_manifest_membership(submitted, split)


def test_invalid_spacing_is_rejected(tmp_path):
    shape = (3, 3, 3)
    invalid = nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), np.eye(4)); invalid.header.set_zooms((0.0, 1.0, 1.0))
    valid = nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), np.eye(4))
    with pytest.raises(ValueError, match="invalid voxel spacing"):
        _validate_geometry(valid, invalid, 1e-5)


def test_statistics_bootstrap_and_paired_direction_are_deterministic():
    values = [0.0, 0.5, 1.0]
    assert distribution_summary(values)["median"] == 0.5
    assert bootstrap_ci(values, "mean", resamples=50, seed=4) == bootstrap_ci(values, "mean", resamples=50, seed=4)
    compared = paired_comparison([{"case_id": "a", "dice": .6, "hd95_mm": 4}], [{"case_id": "a", "dice": .8, "hd95_mm": 2}], "dice", bootstrap_resamples=20)
    assert compared["summary"]["mean"] == pytest.approx(.2)
    hd95 = paired_comparison([{"case_id": "a", "dice": .6, "hd95_mm": 4}], [{"case_id": "a", "dice": .8, "hd95_mm": 2}], "hd95", bootstrap_resamples=20)
    assert hd95["summary"]["mean"] == pytest.approx(2)


def test_results_provenance_and_audit_join_are_written(tmp_path):
    result = [{**record("case_1"), **PROVENANCE, "dice": 1.0, "hd95_mm": 0.0, "evaluation_status": "SUCCESS", "failure_reason": "", "prediction_hash": "p", "reference_hash": "r"}]
    output = tmp_path / "output"; write_evaluation_run(result, output, provenance=PROVENANCE, bootstrap_resamples=20)
    assert (output / "per_case_metrics.csv").is_file() and json.loads((output / "evaluation_manifest.json").read_text())["evaluation_version"] == "evaluation_v1"
    audit = tmp_path / "audit.csv"; audit.write_text("case_id,anisotropy\ncase_1,2.0\n")
    joined = tmp_path / "joined.csv"; join_audit_metadata(output / "per_case_metrics.csv", audit, joined)
    with joined.open() as handle: assert list(csv.DictReader(handle))[0]["audit_anisotropy"] == "2.0"


def test_evaluation_results_are_deterministic_for_identical_inputs(tmp_path):
    pred, ref = tmp_path / "pred", tmp_path / "ref"; pred.mkdir(); ref.mkdir(); mask = np.zeros((3, 3, 3)); mask[1, 1, 1] = 1
    save(pred / "case.nii.gz", mask); save(ref / "case.nii.gz", mask)
    first = evaluate_manifest([record("case")], predictions_dir=pred, references_dir=ref, mapping=MAPPING, provenance=PROVENANCE)
    second = evaluate_manifest([record("case")], predictions_dir=pred, references_dir=ref, mapping=MAPPING, provenance=PROVENANCE)
    assert first == second
