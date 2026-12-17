"""E2 capacity pilot and guarded full training, without changing the experiment.

TIMING trains five epochs on the full frozen training fold. Four warmed epochs
and three geometry-selected held-out scans support a conservative capacity
estimate. Pilot scores are software checks, never model-selection evidence.
FULL starts fresh for 100 epochs. E1 and the original two-epoch smoke are intact.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import time

import blosc2
import numpy as np
import torch
import ct_sampling_runtime as sampling
import ct_resolution_runtime as integrity
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window
from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder

VERSION = "ct_sampling_capacity_v2"
ESTIMATOR_VERSION = "cold_once_warm_upper_tile_cost_v1"
TRAINER = "PanSegAICTSamplingTiming100"
PILOT_EPOCHS = 5
FULL_EPOCHS = 100
TOTAL_BUDGET_SECONDS = 36000
REPORT_RESERVE_SECONDS = 1800


def case_workload(shape, patch):
    """Count the official 50%-overlap tiles, including padding of small axes."""
    if len(shape) != 3 or len(patch) != 3 or min(*shape, *patch) <= 0:
        raise ValueError("Expected positive 3D case and patch shapes")
    padded = [max(int(a), int(b)) for a, b in zip(shape, patch)]
    steps = compute_steps_for_sliding_window(padded, list(patch), .5)
    return math.prod(len(axis) for axis in steps)


def select_timing_cases(workloads, validation):
    """Predeclare first, median and maximum-cost cases without looking at scores."""
    if set(workloads) != set(validation) or len(validation) < 3:
        raise ValueError("Timing workloads must cover the entire held-out fold")
    if any(not isinstance(v, int) or v < 1 for v in workloads.values()):
        raise ValueError("Invalid tile workload")
    ranked = sorted(validation, key=lambda case: (workloads[case], case))
    selected = []
    for case in (sorted(validation)[0], ranked[len(ranked) // 2], ranked[-1]):
        if case not in selected:
            selected.append(case)
    for case in reversed(ranked):
        if len(selected) == 3:
            break
        if case not in selected:
            selected.append(case)
    return selected


def capacity_projection(epochs, timing, workloads, selected, setup_seconds):
    """Charge cold training once; use the slowest warmed epoch with margins.

    Validation uses the largest measured seconds-per-tile across the fixed
    representative cases, plus a 50% margin. Per-case process/export overhead is
    retained in that rate, which deliberately overestimates rather than removes
    it. Case size is a proxy: unmeasured cache/CPU/I/O variation can still matter.
    """
    if len(epochs) != PILOT_EPOCHS:
        raise ValueError("Require five completed epochs, not the old smoke")
    values = [*epochs, setup_seconds]
    if not all(math.isfinite(float(v)) and float(v) >= 0 for v in values) or min(epochs) <= 0:
        raise ValueError("Non-finite or non-positive timing")
    if selected != select_timing_cases(workloads, list(workloads)):
        raise ValueError("Representative cases differ from geometry-only selection")
    records = timing.get("cases", [])
    if len(records) != 3 or [r.get("case_id") for r in records] != selected:
        raise ValueError("Missing representative-case timing")
    if not timing.get("repeat_metrics_unchanged"):
        raise ValueError("Repeated validation changed the saved metrics")
    rates, cold_allowances = [], []
    for row in records:
        cold, warm = float(row["cold_seconds"]), float(row["warm_seconds"])
        if not all(math.isfinite(v) and v > 0 for v in (cold, warm)):
            raise ValueError("Invalid validation timing")
        if row.get("tile_count") != workloads[row["case_id"]]:
            raise ValueError("Validation tile counts differ")
        rates.append(warm / row["tile_count"])
        cold_allowances.append(max(0., cold - warm))
    # Subsequent warmed epochs can be slower than the first. Do not assume a
    # permanent speedup or use the fastest warmed epoch to make a budget pass.
    steady = max(float(v) for v in epochs[1:])
    training = 1.25 * (max(float(epochs[0]), steady) + (FULL_EPOCHS - 1) * steady)
    validation = max(3600., max(cold_allowances) + 1.5 * sum(workloads.values()) * max(rates))
    total = float(setup_seconds) + training + validation + REPORT_RESERVE_SECONDS
    return dict(estimator_version=ESTIMATOR_VERSION, setup_seconds=float(setup_seconds),
                cold_training_epoch_seconds=float(epochs[0]), steady_epoch_upper_seconds=steady,
                training_allowance_seconds=training, validation_allowance_seconds=validation,
                report_reserve_seconds=REPORT_RESERVE_SECONDS,
                measured_warm_seconds_per_tile_upper=max(rates),
                full_validation_tile_count=sum(workloads.values()),
                projected_total_seconds=total, full_runtime_gate_pass=total <= TOTAL_BUDGET_SECONDS)


def native_probabilities(validation, folder, cases, reader):
    """Check probabilities in reader array order against native-grid NIfTI masks."""
    records = []
    for case in cases:
        masks = list(validation.glob(case + ".nii*"))
        refs = list((folder / "gt_segmentations").glob(case + ".nii*"))
        if len(masks) != 1 or len(refs) != 1:
            raise ValueError("Ambiguous native prediction/reference")
        # nnU-Net probabilities use the reader's array order (not nibabel's XYZ).
        mask, _ = reader.read_seg(str(masks[0]))
        with np.load(validation / f"{case}.npz", allow_pickle=False) as archive:
            p = archive["probabilities"]
            if p.shape != (2, *mask.shape[1:]) or not np.isfinite(p).all():
                raise ValueError("Probability shape/finite check failed: " + case)
            if p.min() < -1e-5 or p.max() > 1 + 1e-5 or not np.allclose(p.sum(0), 1, atol=2e-4):
                raise ValueError("Invalid binary class probabilities: " + case)
            if not np.array_equal(np.argmax(p, axis=0), mask[0]):
                raise ValueError("Probability argmax differs from exported mask: " + case)
        records.append({"case_id": case, "probabilities_sha256": integrity.file_hash(validation / f"{case}.npz"),
                        "shape_and_argmax_verified": True})
    return records


class PanSegAICTSamplingTiming100(sampling.PanSegAICTSampling100):
    """Same E2 trainer; only the technical pilot budget and final timing differ."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = PILOT_EPOCHS if os.environ["PANSEGAI_CT_MODE"] == "TIMING" else FULL_EPOCHS
        self._final_timing_case = None

    def do_split(self):
        # Training and online validation always use the unchanged full fold.
        train, val = nnUNetTrainer.do_split(self)
        if self._final_timing_case is not None:
            if self._final_timing_case not in val or self._final_timing_case in train:
                raise ValueError("Timing prediction must be held out")
            return train, [self._final_timing_case]
        return train, val

    def perform_actual_validation(self, save_probabilities=True):
        original = self.output_folder
        if os.environ["PANSEGAI_CT_MODE"] == "FULL":
            return nnUNetTrainer.perform_actual_validation(self, True)
        selection = json.loads(Path(os.environ["PANSEGAI_CT_TIMING_SELECTION"]).read_text())
        cases, workloads = selection["selected_cases"], selection["workloads"]
        records = []
        try:
            for case in cases:
                comparisons = []
                elapsed = []
                for repeat in ("cold", "warm"):
                    # Separate output roots prevent a repeat from silently using
                    # or overwriting a prior prediction. No training occurs here.
                    self._final_timing_case = case
                    self.output_folder = str(Path(original) / "timing_validation" / case / repeat)
                    start = time.monotonic()
                    nnUNetTrainer.perform_actual_validation(self, True)
                    elapsed.append(time.monotonic() - start)
                    summary = json.loads((Path(self.output_folder) / "validation/summary.json").read_text())
                    rows = summary["metric_per_case"]
                    if len(rows) != 1:
                        raise ValueError("Expected one representative case per timing call")
                    comparisons.append({key: rows[0]["metrics"]["1"][key] for key in ("TP", "FP", "FN", "Dice")})
                if comparisons[0] != comparisons[1]:
                    raise ValueError("Cold/warm repeat changed metrics: " + case)
                records.append(dict(case_id=case, tile_count=workloads[case],
                                    cold_seconds=elapsed[0], warm_seconds=elapsed[1]))
            # Assemble the three genuine held-out exports for independent QA.
            destination = Path(original) / "validation"
            destination.mkdir(exist_ok=False)
            for case in cases:
                source = Path(original) / "timing_validation" / case / "warm/validation"
                for suffix in (self.dataset_json["file_ending"], ".npz", ".pkl"):
                    shutil.copy2(source / (case + suffix), destination / (case + suffix))
            compute_metrics_on_folder(str(Path(self.preprocessed_dataset_folder_base) / "gt_segmentations"),
                    str(destination), str(destination / "summary.json"),
                    self.plans_manager.image_reader_writer_class(), self.dataset_json["file_ending"], [1],
                    chill=True, num_processes=2)
            integrity.write_json(os.environ["PANSEGAI_CT_VALIDATION_TIMING"],
                                 {"cases": records, "repeat_metrics_unchanged": True})
        finally:
            self.output_folder = original
            self._final_timing_case = None


def validate_approval(evidence, binding, split, selected, workloads, seed):
    expected = {"status": "TIMING_PILOT_EXECUTION_PASS", "version": VERSION,
                "mode": "TIMING", "fold": 2, "arm": "SAMPLING", "seed": seed,
                "epochs": PILOT_EPOCHS, "binding": binding, "split": split,
                "validated_cases": selected, "workloads": workloads, "locked_cases_used": 0,
                "prediction_geometry_and_metrics_verified": True, "native_probabilities_verified": True}
    if any(evidence.get(k) != v for k, v in expected.items()):
        raise ValueError("Timing evidence does not match this code, input, seed and fold")
    projection = capacity_projection(evidence["epoch_seconds"], evidence["validation_timing"],
                                     workloads, selected, evidence["capacity"]["setup_seconds"])
    if projection != evidence["capacity"] or not projection["full_runtime_gate_pass"]:
        raise ValueError("Capacity evidence fails the 10h admission gate")
    return projection


def run(args):
    from importlib.metadata import version
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    entered = time.monotonic()
    if args.fold != 2 or args.arm != "SAMPLING" or args.seed != 20261008:
        raise ValueError("This pilot is authorised only for unchanged E2 SAMPLING fold 2")
    if not torch.cuda.is_available() or version("nnunetv2") != "2.8.1" or version("batchgeneratorsv2") != "0.3.5":
        raise ValueError("Require CUDA and pinned nnU-Net 2.8.1 / batchgeneratorsv2 0.3.5")
    if not math.isfinite(args.notebook_setup_seconds) or args.notebook_setup_seconds < 0:
        raise ValueError("Missing finite notebook setup timing")
    folder, plans, config, info, splits, manifest, source_contract = integrity.inspect_inputs(args.input_root)
    split = splits[2]
    sampling.verify_training_foreground(folder, config, split["train"])
    # Inputs are immutable. Create fresh committed output before independent
    # baseline verification so its CSV and any early failure record stay here.
    output = args.output_root
    if output.exists():
        raise ValueError("Use a fresh output directory; no checkpoint continuation")
    output.mkdir(parents=True)
    args.output_created = True
    baseline = sampling.baseline_preflight(args.input_root, 2, folder, split, True,
                                           table_path=output / "baseline_independent_case_metrics.csv")
    workloads = {}
    shapes = {}
    for case in split["val"]:
        array = blosc2.open(str(folder / config["data_identifier"] / f"{case}.b2nd"), mode="r")
        shape = tuple(int(v) for v in array.shape[1:])
        shapes[case] = list(shape)
        workloads[case] = case_workload(shape, config["patch_size"])
        del array
    selected = select_timing_cases(workloads, split["val"])
    binding = {"timing_runtime_sha256": integrity.file_hash(__file__),
               "sampling_runtime_sha256": integrity.file_hash(sampling.__file__),
               "integrity_helper_sha256": integrity.file_hash(integrity.__file__),
               "manifest_sha256": integrity.file_hash(manifest),
               "preprocessing_sha256": integrity.file_hash(source_contract), "plans_sha256": integrity.PLAN_HASH,
               "policy": sampling.sampling_policy(int(config["batch_size"]), args.arm),
               "historical_baseline": baseline, "gpu": torch.cuda.get_device_name(0),
               "versions": {p: version(p) for p in ("torch", "nnunetv2", "batchgeneratorsv2", "numpy", "scipy")},
               "probability_exports": True, "inference_mirroring": True, "tile_step_size": .5,
               "resources": {"training_gpus": 1, "augmentation_workers": 2, "export_workers": 2}}
    if args.mode == "FULL":
        if args.approval is None:
            raise ValueError("FULL requires reviewed v2 timing evidence")
        validate_approval(json.loads(args.approval.read_text()), binding, split, selected, workloads, args.seed)
    local = output / "nnUNet_preprocessed" / folder.name
    local.mkdir(parents=True)
    cases = selected if args.mode == "TIMING" else split["val"]
    for path in folder.iterdir():
        if path.name == "gt_segmentations":
            integrity.write_reference_shell(path, local / path.name, cases, info["file_ending"])
        elif path.is_dir():
            (local / path.name).symlink_to(path.resolve(), target_is_directory=True)
        else:
            shutil.copy2(path, local / path.name)
    selection = {"selected_cases": selected, "workloads": workloads, "preprocessed_shapes": shapes,
                 "selection_reason": "First sorted ID, median and largest sliding-window workload; no metrics used"}
    integrity.write_json(output / "timing_selection.json", selection)
    import nnunetv2
    module = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/PanSegAICTSamplingTimingE2.py"
    if module.exists() and integrity.file_hash(module) != binding["timing_runtime_sha256"]:
        raise ValueError("Existing timing trainer differs; start a clean saved session")
    shutil.copy2(__file__, module)
    env = dict(os.environ, nnUNet_raw=str(output / "unused_raw"), nnUNet_preprocessed=str(local.parent),
               nnUNet_results=str(output / "nnUNet_results"), nnUNet_compile="true", OMP_NUM_THREADS="2",
               # nnUNet_def_n_proc is the actual v2.8.1 export-pool setting;
               # nnUNet_n_proc_export alone does not control that pool.
               nnUNet_n_proc_DA="2", nnUNet_def_n_proc="2", nnUNet_n_proc_export="2", MPLBACKEND="Agg",
               PANSEGAI_CT_MODE=args.mode, PANSEGAI_CT_ARM=args.arm, PANSEGAI_CT_SEED=str(args.seed),
               PANSEGAI_CT_TIMING_SELECTION=str(output / "timing_selection.json"),
               PANSEGAI_CT_VALIDATION_TIMING=str(output / "validation_timing.json"),
               PANSEGAI_CT_SAMPLING_AUDIT=str(output / "sampling_audit"),
               PYTHONPATH=str(Path(__file__).parent) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0")
    command = ["nnUNetv2_train", "901", "3d_fullres", "2", "-tr", TRAINER,
               "-p", "nnUNetPlans", "-device", "cuda", "--npz"]
    setup = args.notebook_setup_seconds + time.monotonic() - entered
    intent = dict(version=VERSION, mode=args.mode, fold=2, arm=args.arm, seed=args.seed,
                  epochs=PILOT_EPOCHS if args.mode == "TIMING" else FULL_EPOCHS,
                  split=split, binding=binding, validated_cases=cases,
                  setup_seconds=setup, command=command)
    integrity.write_json(output / "run_intent.json", intent)
    started = time.monotonic()
    with (output / "training.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=5400 if args.mode == "TIMING" else max(1., TOTAL_BUDGET_SECONDS - setup - REPORT_RESERVE_SECONDS))
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if code:
        raise RuntimeError("Training/validation failed; preserve logs and do not promote")
    checkpoint = output / "nnUNet_results" / folder.name / f"{TRAINER}__nnUNetPlans__3d_fullres/fold_2/checkpoint_final.pth"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["current_epoch"] != intent["epochs"] or saved["trainer_name"] != TRAINER:
        raise ValueError("Final checkpoint epoch/trainer mismatch")
    del saved
    validation = checkpoint.parent / "validation"
    metrics = integrity.validate_predictions(validation, folder, cases, output / "independent_case_metrics.csv")
    probabilities = native_probabilities(validation, folder, cases, PlansManager(plans).image_reader_writer_class())
    audits = [json.loads(line) for path in (output / "sampling_audit").glob("*.jsonl")
              for line in path.read_text().splitlines()]
    if len(audits) < 16 or {r["force_foreground"] for r in audits} != {True, False} or any(r["probability"] != .67 for r in audits):
        raise ValueError("Missing/wrong forced and random crop sampling evidence")
    epoch_seconds = [float(v) for v in re.findall(r"Epoch time:\s*([0-9.]+)", (output / "training.log").read_text())]
    if len(epoch_seconds) != intent["epochs"] or not all(math.isfinite(v) and v > 0 for v in epoch_seconds):
        raise ValueError("Missing completed epoch timing")
    evidence = dict(intent, status="TIMING_PILOT_EXECUTION_PASS" if args.mode == "TIMING" else "FULL_FOLD_TRAIN_AND_VALIDATION_PASS",
                    workloads=workloads, epoch_seconds=epoch_seconds, locked_cases_used=0,
                    prediction_geometry_and_metrics_verified=True, native_probabilities_verified=True,
                    probability_exports=probabilities, checkpoint_sha256=integrity.file_hash(checkpoint),
                    sampling_audit={"prefetch_decisions": len(audits), "forced_fraction": sum(r["force_foreground"] for r in audits) / len(audits)},
                    mean_dice=float(np.mean([r["dice"] for r in metrics])), quality_improvement_proven=False)
    if args.mode == "TIMING":
        evidence["validation_timing"] = json.loads((output / "validation_timing.json").read_text())
        evidence["capacity"] = capacity_projection(epoch_seconds, evidence["validation_timing"], workloads, selected, setup)
    else:
        evidence["paired_comparison"] = integrity.paired_analysis(args.input_root, folder, plans, config, split,
                        2, validation, metrics, output)
        report = output / "Result_Interpretation.md"
        report.write_text(report.read_text().replace("# E1:", "# E2 foreground sampling:"))
    evidence["worker_elapsed_seconds"] = time.monotonic() - entered
    evidence["total_elapsed_seconds"] = args.notebook_setup_seconds + evidence["worker_elapsed_seconds"]
    if args.mode == "FULL" and evidence["total_elapsed_seconds"] > TOTAL_BUDGET_SECONDS:
        raise ValueError("Full run exceeded the 10h total budget; do not mark accepted")
    integrity.write_json(output / "experiment_contract.json", evidence)
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["TIMING", "FULL"], default="TIMING")
    parser.add_argument("--fold", type=int, default=2)
    parser.add_argument("--arm", default="SAMPLING")
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--notebook-setup-seconds", type=float, required=True)
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args()
    def stop_requested(signum, frame):
        raise KeyboardInterrupt("Stop requested; terminate the pilot process group")
    signal.signal(signal.SIGTERM, stop_requested)
    def total_budget_reached(signum, frame):
        raise TimeoutError("10h total budget reached, including setup/reporting; not accepted")
    if args.mode == "FULL":
        signal.signal(signal.SIGALRM, total_budget_reached)
        signal.setitimer(signal.ITIMER_REAL, max(1., TOTAL_BUDGET_SECONDS - args.notebook_setup_seconds))
    try:
        run(args)
    except Exception as error:
        if getattr(args, "output_created", False):
            integrity.write_json(args.output_root / "failure.json", {"status": "FAILED_NOT_ACCEPTED", "error": str(error)})
        raise
