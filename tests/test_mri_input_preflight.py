import hashlib
import json

import pytest

from pansegai.evaluation.mri_input_preflight import (
    assess_t2_inputs, load_sequence_reviews, review_completed_mri_metrics,
)


def fixture():
    """Clearly synthetic metadata; no real acquisition is certified by tests."""
    row = {"case_id": "SYNTHETIC_ONLY", "modality": "MRI", "sequence": "T2",
           "image_sha256": "a" * 64, "reference_sha256": "b" * 64}
    proof = {**row, "sequence_verified": True, "review_document_sha256": "c" * 64}
    dataset = {"channel_names": {"0": "T2"}, "labels": {"background": 0, "pancreas": 1}}
    plans = {"image_reader_writer": "SimpleITKIO", "configurations": {"3d_fullres": {
        "normalization_schemes": ["ZScoreNormalization"], "use_mask_for_norm": [False]}}}
    return row, proof, dataset, plans


def test_verified_t2_metadata_passes_compatibility_without_accuracy_promise():
    row, proof, dataset, plans = fixture()
    result = assess_t2_inputs([row], dataset, plans, [proof])
    assert result["sequence_gate_passed"] and not result["accuracy_guaranteed"]


@pytest.mark.parametrize("sequence", ["UNKNOWN", "T1", "PROBABLE_T1", "T2_LIKE", ""])
def test_unverified_or_wrong_sequence_blocks_entire_job(sequence):
    row, proof, dataset, plans = fixture()
    result = assess_t2_inputs([{**row, "sequence": sequence}], dataset, plans, [proof])
    assert not result["sequence_gate_passed"] and not result["case_subset_created"]


def test_plain_t2_string_without_bound_review_is_not_enough():
    row, _, dataset, plans = fixture()
    assert not assess_t2_inputs([row], dataset, plans, [])["sequence_gate_passed"]


def test_wrong_image_identity_is_rejected():
    row, proof, dataset, plans = fixture()
    proof["image_sha256"] = "d" * 64
    assert not assess_t2_inputs([row], dataset, plans, [proof])["sequence_gate_passed"]


def test_channel_order_and_normalization_cannot_be_switched():
    row, proof, dataset, plans = fixture()
    dataset["channel_names"] = {"0": "T1", "1": "T2"}
    plans["configurations"]["3d_fullres"]["use_mask_for_norm"] = [True]
    result = assess_t2_inputs([row], dataset, plans, [proof])
    assert set(result["model_recipe_issues"]) == {
        "EXPECTED_ONE_CHANNEL_0_T2", "SAVED_NORMALIZATION_MASK_POLICY_CHANGED"}


def test_review_loader_rejects_heuristics_corruption_and_path_escape(tmp_path):
    row, _, _, _ = fixture()
    path = tmp_path / "review.json"
    review = {"schema": "MRI_SEQUENCE_REVIEW_V1", "review_status": "VERIFIED",
              "verification_method": "TE_HEURISTIC", "reviewer": "SYNTHETIC_FIXTURE",
              "source_record_reference": "SYNTHETIC_NOT_REAL", "cases": [row]}
    path.write_text(json.dumps(review))
    descriptor = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="acquisition review"):
        load_sequence_reviews(tmp_path, [descriptor])
    review["verification_method"] = "PUBLISHER_CASE_SEQUENCE_REGISTRY"
    path.write_text(json.dumps(review))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_sequence_reviews(tmp_path, [descriptor])
    descriptor["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert load_sequence_reviews(tmp_path, [descriptor])[0]["case_id"] == row["case_id"]
    with pytest.raises(ValueError, match="inside"):
        load_sequence_reviews(tmp_path, [{**descriptor, "path": "../review.json"}])


def test_all_zero_alert_retains_empty_and_nonempty_errors_without_retry():
    rows = [{"case_id": "EMPTY", "status": "SCORED", "dice": 0, "tp": 0, "fp": 0, "fn": 10},
            {"case_id": "MISPLACED", "status": "SCORED", "dice": 0, "tp": 0, "fp": 7, "fn": 10}]
    result = review_completed_mri_metrics(rows, ["EMPTY", "MISPLACED"])
    assert result["status"] == "QUALITY_REVIEW_REQUIRED_ALL_ZERO_DICE"
    assert result["mean_dice"] == 0 and result["empty_predictions"] == 1
    assert not result["scores_or_predictions_changed"] and not result["automatic_retry"]


def test_partial_accounting_or_corrupt_metrics_never_look_like_quality_pass():
    row = {"case_id": "CASE", "status": "SCORED", "dice": 0, "tp": 1, "fp": 0, "fn": 1}
    with pytest.raises(ValueError, match="accounting"):
        review_completed_mri_metrics([row], ["CASE", "MISSING"])
    with pytest.raises(ValueError, match="does not match"):
        review_completed_mri_metrics([row], ["CASE"])
