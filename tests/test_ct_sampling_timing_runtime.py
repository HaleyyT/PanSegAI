"""Capacity pilot safeguards; synthetic tests do not claim real GPU execution."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("torch", reason="Install the nnunet extra for CPU experiment-runtime tests")
pytest.importorskip("nnunetv2", reason="Install the nnunet extra for pinned timing-runtime tests")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ct_sampling_timing_runtime as runtime
import build_ct_sampling_timing_notebook as builder


def test_baseline_preflight_keeps_readonly_inputs_unchanged(tmp_path, monkeypatch, make_directory_alias):
    """Exercise real NIfTI/confusion verification with Kaggle-like immutable input."""
    import nibabel as nib
    helper = runtime.integrity
    inputs = tmp_path / "input"
    baseline = inputs / "baseline"
    validation = baseline / "validation"
    refs = inputs / "preprocessed" / "gt_segmentations"
    validation.mkdir(parents=True)
    refs.mkdir(parents=True)
    mask = np.zeros((3, 4, 5), dtype=np.uint8)
    mask[1, 1, 1] = 1
    for destination in (validation / "case.nii.gz", refs / "case.nii.gz"):
        nib.save(nib.Nifti1Image(mask, np.eye(4)), destination)
    summary = {"metric_per_case": [{"prediction_file": "case.nii.gz",
                "metrics": {"1": {"TP": 1, "FP": 0, "FN": 0, "Dice": 1.0}}}]}
    (validation / "summary.json").write_text(json.dumps(summary))
    contract = dict(trainer="nnUNetTrainer_100epochs", frozen_manifest_sha256=helper.MANIFEST_HASH,
                    preprocessing_contract_sha256=helper.PREPROCESS_HASH, status="PASS", fold=2,
                    planned_training_epochs=100, locked_internal_case_count_used=0,
                    validation_case_count=1, validation_relative_path="validation",
                    validation_summary_sha256=helper.file_hash(validation / "summary.json"))
    (baseline / "fold_2_run_contract.json").write_text(json.dumps(contract))
    before = {str(p.relative_to(inputs)): helper.file_hash(p) for p in inputs.rglob("*") if p.is_file()}
    original_open = Path.open

    def readonly_open(path, mode="r", *args, **kwargs):
        if path.resolve().is_relative_to(inputs.resolve()) and any(flag in mode for flag in "wax+"):
            raise OSError(30, "Read-only file system", str(path))
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", readonly_open)
    output = tmp_path / "working"
    output.mkdir()
    csv = output / "baseline_independent_case_metrics.csv"
    result = runtime.sampling.baseline_preflight(inputs, 2, refs.parent, {"val": ["case"]}, True, csv)
    assert result["validation_summary_sha256"] == contract["validation_summary_sha256"]
    assert csv.exists() and "case,1.0" in csv.read_text()
    after = {str(p.relative_to(inputs)): helper.file_hash(p) for p in inputs.rglob("*") if p.is_file()}
    assert after == before
    for unsafe in (None, inputs / "metrics.csv"):
        with pytest.raises(ValueError, match="outside the input root"):
            runtime.sampling.baseline_preflight(inputs, 2, refs.parent, {"val": ["case"]}, True, unsafe)
    # Symlinks cannot disguise an input path as a writable destination.
    make_directory_alias(output / "input_link", inputs)
    with pytest.raises(ValueError, match="outside the input root"):
        runtime.sampling.baseline_preflight(inputs, 2, refs.parent, {"val": ["case"]}, True,
                                            output / "input_link" / "metrics.csv")


def example():
    workloads = {"a": 10, "b": 20, "c": 30, "d": 40}
    selected = runtime.select_timing_cases(workloads, list(workloads))
    timing = {"repeat_metrics_unchanged": True, "cases": [
        {"case_id": case, "tile_count": workloads[case], "cold_seconds": workloads[case] + 20,
         "warm_seconds": workloads[case]} for case in selected]}
    return workloads, selected, timing


def test_official_tile_count_and_padding():
    assert runtime.case_workload([8, 8, 8], [8, 8, 8]) == 1
    assert runtime.case_workload([4, 8, 8], [8, 8, 8]) == 1
    assert runtime.case_workload([12, 12, 12], [8, 8, 8]) == 8
    with pytest.raises(ValueError):
        runtime.case_workload([0, 8, 8], [8, 8, 8])


def test_selection_is_geometry_only_deterministic_and_includes_largest():
    workloads, selected, _ = example()
    assert selected == ["a", "c", "d"]
    assert runtime.select_timing_cases(dict(reversed(list(workloads.items()))), list(reversed(workloads))) == selected
    assert len(runtime.select_timing_cases({"a": 9, "b": 9, "c": 9}, ["a", "b", "c"])) == 3
    with pytest.raises(ValueError):
        runtime.select_timing_cases(workloads, ["a", "b", "c"])


def test_training_startup_charged_once_and_slowest_warm_epoch_used():
    workloads, selected, timing = example()
    result = runtime.capacity_projection([250, 170, 175, 172, 174], timing, workloads, selected, 400)
    assert result["steady_epoch_upper_seconds"] == 175
    assert result["training_allowance_seconds"] == 1.25 * (250 + 99 * 175)
    assert result["setup_seconds"] == 400
    assert result["validation_allowance_seconds"] >= 3600
    assert result["report_reserve_seconds"] == 1800
    assert result["full_runtime_gate_pass"]
    slower = runtime.capacity_projection([250, 170, 280, 172, 174], timing, workloads, selected, 400)
    assert slower["steady_epoch_upper_seconds"] == 280
    assert not slower["full_runtime_gate_pass"]


def test_larger_full_case_workload_increases_projection_without_changing_selection():
    workloads, selected, timing = example()
    first = runtime.capacity_projection([250, 170, 175, 172, 174], timing, workloads, selected, 400)
    larger = {case: cost * 100 for case, cost in workloads.items()}
    altered = copy.deepcopy(timing)
    for row in altered["cases"]:
        row["tile_count"] *= 100
        row["cold_seconds"] *= 100
        row["warm_seconds"] *= 100
    second = runtime.capacity_projection([250, 170, 175, 172, 174], altered, larger, selected, 400)
    assert second["projected_total_seconds"] > first["projected_total_seconds"]
    assert not second["full_runtime_gate_pass"]


@pytest.mark.parametrize("kind", ["old_epochs", "nan", "changed_repeat", "wrong_case", "wrong_tile", "negative_setup"])
def test_bad_capacity_evidence_rejected(kind):
    workloads, selected, timing = example()
    epochs, setup = [250, 170, 175, 172, 174], 400
    if kind == "old_epochs":
        epochs = [250, 170]
    elif kind == "nan":
        epochs[2] = float("nan")
    elif kind == "changed_repeat":
        timing["repeat_metrics_unchanged"] = False
    elif kind == "wrong_case":
        timing["cases"][0]["case_id"] = "b"
    elif kind == "wrong_tile":
        timing["cases"][0]["tile_count"] = 99
    elif kind == "negative_setup":
        setup = -1
    with pytest.raises(ValueError):
        runtime.capacity_projection(epochs, timing, workloads, selected, setup)


def approval():
    workloads, selected, timing = example()
    epochs = [250, 170, 175, 172, 174]
    split = {"train": ["x", "y"], "val": list(workloads)}
    binding = {"code": "synthetic", "gpu": "T4", "probability_exports": True}
    evidence = dict(status="TIMING_PILOT_EXECUTION_PASS", version=runtime.VERSION,
                    mode="TIMING", fold=2, arm="SAMPLING", seed=20261008,
                    epochs=5, binding=binding, split=split, validated_cases=selected,
                    workloads=workloads, locked_cases_used=0,
                    prediction_geometry_and_metrics_verified=True, native_probabilities_verified=True,
                    epoch_seconds=epochs, validation_timing=timing,
                    capacity=runtime.capacity_projection(epochs, timing, workloads, selected, 400))
    return evidence, binding, split, selected, workloads


def test_approval_recomputed_not_trusted_flag():
    evidence, binding, split, selected, workloads = approval()
    runtime.validate_approval(evidence, binding, split, selected, workloads, 20261008)
    evidence["capacity"]["projected_total_seconds"] = 1
    with pytest.raises(ValueError):
        runtime.validate_approval(evidence, binding, split, selected, workloads, 20261008)


@pytest.mark.parametrize("key,value", [("mode", "SMOKE"), ("epochs", 2), ("arm", "CONTROL"),
                                      ("locked_cases_used", 1), ("native_probabilities_verified", False)])
def test_wrong_approval_rejected(key, value):
    evidence, binding, split, selected, workloads = approval()
    evidence[key] = value
    with pytest.raises(ValueError):
        runtime.validate_approval(evidence, binding, split, selected, workloads, 20261008)


def test_changed_code_or_gpu_rejected():
    evidence, binding, split, selected, workloads = approval()
    for key in ("code", "gpu"):
        altered = {**binding, key: "changed"}
        with pytest.raises(ValueError):
            runtime.validate_approval(evidence, altered, split, selected, workloads, 20261008)


def test_full_fold_preserved_until_final_timing_prediction(monkeypatch):
    trainer = object.__new__(runtime.PanSegAICTSamplingTiming100)
    trainer._final_timing_case = None
    monkeypatch.setattr(runtime.nnUNetTrainer, "do_split", lambda self: (["x", "y"], ["a", "b", "c"]))
    assert trainer.do_split() == (["x", "y"], ["a", "b", "c"])
    trainer._final_timing_case = "b"
    assert trainer.do_split() == (["x", "y"], ["b"])
    trainer._final_timing_case = "x"
    with pytest.raises(ValueError):
        trainer.do_split()


@pytest.mark.parametrize("changed", [False, True])
def test_actual_validation_repeats_without_training_and_restores_scope(tmp_path, monkeypatch, changed):
    workloads, selected, _ = example()
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"selected_cases": selected, "workloads": workloads}))
    monkeypatch.setenv("PANSEGAI_CT_MODE", "TIMING")
    monkeypatch.setenv("PANSEGAI_CT_TIMING_SELECTION", str(selection))
    monkeypatch.setenv("PANSEGAI_CT_VALIDATION_TIMING", str(tmp_path / "timing.json"))
    trainer = object.__new__(runtime.PanSegAICTSamplingTiming100)
    trainer.output_folder = str(tmp_path / "fold_2")
    trainer.preprocessed_dataset_folder_base = str(tmp_path / "data")
    trainer.dataset_json = {"file_ending": ".nii.gz"}
    trainer.plans_manager = type("Plan", (), {"image_reader_writer_class": object})()
    trainer._final_timing_case = None
    calls = []
    def fake_validation(self, probabilities):
        assert probabilities is True
        case = self._final_timing_case
        calls.append(case)
        destination = Path(self.output_folder) / "validation"
        destination.mkdir(parents=True)
        for suffix in (".nii.gz", ".npz", ".pkl"):
            (destination / (case + suffix)).write_bytes(b"synthetic")
        tp = 11 if changed and len(calls) == 2 else 10
        (destination / "summary.json").write_text(json.dumps({"metric_per_case": [
            {"metrics": {"1": {"TP": tp, "FP": 2, "FN": 3, "Dice": .8}}}]}))
    monkeypatch.setattr(runtime.nnUNetTrainer, "perform_actual_validation", fake_validation)
    monkeypatch.setattr(runtime, "compute_metrics_on_folder", lambda *args, **kwargs: None)
    clock = iter(range(20))
    monkeypatch.setattr(runtime.time, "monotonic", lambda: next(clock))
    if changed:
        with pytest.raises(ValueError, match="changed"):
            trainer.perform_actual_validation()
    else:
        trainer.perform_actual_validation()
        assert calls == ["a", "a", "c", "c", "d", "d"]
        assert sorted(p.stem for p in (tmp_path / "fold_2/validation").glob("*.npz")) == selected
        assert json.loads((tmp_path / "timing.json").read_text())["repeat_metrics_unchanged"]
    assert trainer.output_folder == str(tmp_path / "fold_2")
    assert trainer._final_timing_case is None


@pytest.mark.parametrize("bad", [None, "nan", "argmax", "sum", "shape"])
def test_native_reader_order_probabilities(tmp_path, bad):
    validation = tmp_path / "validation"
    reference = tmp_path / "data/gt_segmentations"
    validation.mkdir(); reference.mkdir(parents=True)
    (validation / "a.nii.gz").write_bytes(b"mask")
    (reference / "a.nii.gz").write_bytes(b"ref")
    mask = np.ones((1, 3, 4, 5), dtype=np.uint8)
    p = np.stack([np.full((3, 4, 5), .2), np.full((3, 4, 5), .8)])
    if bad == "nan": p[0, 0, 0, 0] = np.nan
    if bad == "argmax": p = p[::-1]
    if bad == "sum": p *= .5
    if bad == "shape": p = p[:, :2]
    np.savez_compressed(validation / "a.npz", probabilities=p)
    reader = type("Reader", (), {"read_seg": lambda self, path: (mask, {})})()
    if bad:
        with pytest.raises(ValueError):
            runtime.native_probabilities(validation, tmp_path / "data", ["a"], reader)
    else:
        assert runtime.native_probabilities(validation, tmp_path / "data", ["a"], reader)[0]["shape_and_argmax_verified"]


def test_generated_pilot_and_full_are_syntax_valid_and_guarded():
    notebook = builder.build()
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert "RUN_MODE = 'TIMING'" in code[0]
    for cell in code:
        compile(cell, "timing-test", "exec")
    with pytest.raises(ValueError):
        builder.build("FULL")
    evidence, *_ = approval()
    full = builder.build("FULL", evidence)
    for cell in full["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "full-test", "exec")
