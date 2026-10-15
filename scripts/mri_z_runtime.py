"""Guarded MRI Z-acquisition pilot: fresh runs, frozen data, traceable evidence.

SMOKE trains five epochs on the real 200-case training fold, preserving the full
100-case online-validation pool. Three geometry-selected final scans are each
predicted twice. FULL requires exact reviewed evidence and starts from scratch.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import shutil
import signal
import subprocess
import threading
import time

import blosc2
import numpy as np
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_100epochs
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window
import mri_z_acquisition as acquisition

VERSION = "mri_z_acquisition_pilot_v1"
TRAINER = "PanSegAIMRIZAcquisition100"
MANIFEST_HASH = "5ce5ba0a4b64a9fdd8cc88df7c1b6f182cd9c582a9ccaa18f0acb205cbdc3a97"
PREPROCESS_HASH = "a4b21b4cb87afd8bb04ae015ab05d95fd8dd929b5b8e61c9bda8b5a0f4bfaa82"
PLAN_HASH = "8362e8e814d1ff3b6a53a468fcd8476041bd6c15bb0fdf0512baa5445de63993"
BUDGET = 36000


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_preprocessing_contract(contract, manifest_hash, cases, splits, nnunet_version):
    """Self-contained equivalent of the baseline's frozen-artifact gate.

    The old portable workflow dataset predates run_mri_fold_training.py. Do not
    import an unshipped local helper and assume it exists in the Kaggle package.
    """
    if (contract.get("status") != "PREPROCESSING_COMPLETE"
            or contract.get("protocol_manifest_sha256") != manifest_hash
            or contract.get("case_ids") != sorted(cases)
            or contract.get("splits") != splits
            or contract.get("nnunet_version") != nnunet_version
            or contract.get("source_verified") is not True):
        raise ValueError("Full MRI preprocessing does not match the frozen protocol")
    for split in splits:
        if (set(split["train"]) & set(split["val"])
                or set(split["train"]) | set(split["val"]) != set(cases)):
            raise ValueError("Frozen training/validation membership is invalid")


def run_training(command, log_path, env, timeout):
    """Stream real progress and terminate the whole owned worker group on error."""
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, start_new_session=True)
    def drain():
        with log_path.open("w") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        process.wait(timeout=timeout)
        if process.returncode:
            raise RuntimeError(f"MRI training exited {process.returncode}; preserve training.log")
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise
    finally:
        reader.join(timeout=30)


def workload(shape, patch):
    if len(shape) != 3 or len(patch) != 3 or min(*shape, *patch) <= 0:
        raise ValueError("Invalid sliding-window geometry")
    shape = [max(int(a), int(b)) for a, b in zip(shape, patch)]
    return int(np.prod([len(v) for v in compute_steps_for_sliding_window(shape, patch, .5)]))


def select_cases(workloads, validation):
    if set(workloads) != set(validation) or len(validation) < 3 or any(v < 1 for v in workloads.values()):
        raise ValueError("Timing census must cover the full held-out fold")
    ranked = sorted(validation, key=lambda c: (workloads[c], c))
    chosen = list(dict.fromkeys([sorted(validation)[0], ranked[len(ranked)//2], ranked[-1]]))
    for case in reversed(ranked):
        if len(chosen) == 3:
            break
        if case not in chosen:
            chosen.append(case)
    return chosen


def project_capacity(epochs, timing, workloads, selected, setup):
    if len(epochs) != 5 or not all(math.isfinite(v) and v > 0 for v in epochs):
        raise ValueError("Require five measured finite epoch timings")
    if not math.isfinite(setup) or setup < 0 or not timing.get("repeat_metrics_unchanged"):
        raise ValueError("Invalid setup or repeat-inference evidence")
    rows = timing["cases"]
    if len(rows) != 3 or {r["case_id"] for r in rows} != set(selected):
        raise ValueError("Missing geometry-selected timing cases")
    for row in rows:
        if (row["tile_count"] != workloads[row["case_id"]]
                or not all(math.isfinite(row[k]) and row[k] > 0 for k in ("cold_seconds", "warm_seconds"))):
            raise ValueError("Invalid measured validation workload/timing")
    steady = max(epochs[1:])
    train = 1.25 * (max(epochs[0], steady) + 99 * steady)
    # A fixed per-volume floor avoids pretending that metadata/export overhead
    # scales only with the number of network tiles in small volumes.
    per_tile = max(r["warm_seconds"] / r["tile_count"] for r in rows)
    cold = max(max(0., r["cold_seconds"] - r["warm_seconds"]) for r in rows)
    validation = max(3600., cold + 1.5 * sum(max(15., n * per_tile) for n in workloads.values()))
    total = setup + train + validation + 1800.
    return {"estimator": "cold_once_max_four_warm_full_tile_census_v1", "setup_seconds": setup,
            "steady_epoch_upper_seconds": steady, "training_allowance_seconds": train,
            "validation_allowance_seconds": validation, "report_reserve_seconds": 1800.,
            "projected_total_seconds": total, "full_runtime_gate_pass": total <= BUDGET,
            "limitation": "Three cases and tile-count proxy cannot guarantee wall time; finite guard and account quota also required"}


def validate_approval(evidence, binding, split, selected, workloads, arm, seed):
    expected = dict(status="MRI_Z_SMOKE_EXECUTION_PASS", version=VERSION, mode="SMOKE",
                    fold=2, arm=arm, seed=seed, epochs=5, binding=binding, split=split,
                    validated_cases=selected, workloads=workloads, locked_cases_used=0,
                    native_exports_verified=True, finite_training_verified=True,
                    augmentation_audit_verified=True)
    if any(evidence.get(k) != v for k, v in expected.items()):
        raise ValueError("Smoke approval does not match this exact MRI experiment")
    capacity = project_capacity(evidence["epoch_seconds"], evidence["validation_timing"], workloads,
                                selected, evidence["capacity"]["setup_seconds"])
    if capacity != evidence["capacity"] or not capacity["full_runtime_gate_pass"]:
        raise ValueError("Smoke fails the conservative 10-hour full-run gate")
    return capacity


class PanSegAIMRIZAcquisition100(nnUNetTrainer_100epochs):
    """Same 100-epoch nnU-Net recipe; one image-only training operator differs."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 5 if os.environ["PANSEGAI_MRI_Z_MODE"] == "SMOKE" else 100
        self.seed = int(os.environ["PANSEGAI_MRI_Z_SEED"])
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self._final_case = None

    def initialize(self):
        super().initialize()
        # Initial parameter identity can be compared against a future matched
        # control. CUDA/compile and asynchronous augmentation remain nondeterministic.
        net = getattr(self.network, "_orig_mod", self.network)
        digest = hashlib.sha256()
        for name, tensor in sorted(net.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
        write_json(Path(self.output_folder) / "initialisation.json", {
            "seed": self.seed, "initial_state_sha256": digest.hexdigest(),
            "deterministic_training_guaranteed": False})

    def do_split(self):
        train, val = super().do_split()
        if self._final_case is not None:
            if self._final_case not in val or self._final_case in train:
                raise ValueError("Final smoke case must be held out")
            return train, [self._final_case]
        return train, val

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch = self.configuration_manager.patch_size
        rotation, dummy, initial, mirrors = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        if not dummy or list(self.plans_manager.transpose_forward) != [0, 1, 2]:
            raise ValueError("MRI acquisition implementation requires the reviewed dummy-2D/identity-axis plan")
        scales = self._get_deep_supervision_scales()
        common = dict(is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
                      regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
                      ignore_label=self.label_manager.ignore_label)
        transform = self.get_training_transforms(patch, rotation, scales, mirrors, dummy,
                              use_mask_for_norm=self.configuration_manager.use_mask_for_norm, **common)
        policy = json.loads(Path(os.environ["PANSEGAI_MRI_Z_POLICY"]).read_text())
        transform.transforms.insert(0, acquisition.SourceHaloZTransform(policy,
                      os.environ["PANSEGAI_MRI_Z_ARM"], self.seed, os.environ["PANSEGAI_MRI_Z_AUDIT"]))
        validation_transform = self.get_validation_transforms(scales, **common)
        tr, val = self.get_tr_and_val_datasets()
        tr = acquisition.ContextDataset(tr, policy)
        kwargs = dict(oversample_foreground_percent=self.oversample_foreground_percent,
                      probabilistic_oversampling=self.probabilistic_oversampling)
        dl_tr = acquisition.ContextLoader(tr, self.batch_size, initial, patch, self.label_manager,
                                         transforms=transform, **kwargs)
        dl_val = nnUNetDataLoader(val, self.batch_size, patch, patch, self.label_manager,
                                 transforms=validation_transform, **kwargs)
        # Fixed worker configuration in both arms; operator owns a separate RNG.
        tr_gen = NonDetMultiThreadedAugmenter(dl_tr, None, num_processes=2, num_cached=6,
                        seeds=[self.seed + 1001, self.seed + 1002], pin_memory=self.device.type == "cuda", wait_time=.002)
        val_gen = NonDetMultiThreadedAugmenter(dl_val, None, num_processes=1, num_cached=3,
                        seeds=[self.seed + 2001], pin_memory=self.device.type == "cuda", wait_time=.002)
        next(tr_gen)
        next(val_gen)
        return tr_gen, val_gen

    def perform_actual_validation(self, save_probabilities=True):
        if os.environ["PANSEGAI_MRI_Z_MODE"] == "FULL":
            return super().perform_actual_validation(True)
        from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder
        selection = json.loads(Path(os.environ["PANSEGAI_MRI_Z_SELECTION"]).read_text())
        original = self.output_folder
        records = []
        destination = Path(original) / "validation"
        destination.mkdir(exist_ok=False)
        try:
            for case in selection["selected_cases"]:
                saved_metrics, seconds, warm_source = [], [], None
                for repeat in ("cold", "warm"):
                    self._final_case = case
                    self.output_folder = str(Path(original) / "timing_validation" / case / repeat)
                    Path(self.output_folder).mkdir(parents=True)
                    started = time.monotonic()
                    super().perform_actual_validation(True)
                    seconds.append(time.monotonic() - started)
                    source = Path(self.output_folder) / "validation"
                    entries = json.loads((source / "summary.json").read_text())["metric_per_case"]
                    if len(entries) != 1:
                        raise ValueError("Smoke validation leaked beyond the requested case")
                    saved_metrics.append(entries[0]["metrics"]["1"])
                    warm_source = source
                if any(saved_metrics[0][k] != saved_metrics[1][k] for k in ("TP", "FP", "FN", "Dice")):
                    raise ValueError("Repeated MRI inference changed the confusion counts")
                for suffix in (".nii.gz", ".npz", ".pkl"):
                    shutil.copy2(warm_source / (case + suffix), destination / (case + suffix))
                records.append({"case_id": case, "tile_count": selection["workloads"][case],
                                "cold_seconds": seconds[0], "warm_seconds": seconds[1]})
            write_json(os.environ["PANSEGAI_MRI_Z_TIMING"], {"repeat_metrics_unchanged": True, "cases": records})
            compute_metrics_on_folder(str(Path(self.preprocessed_dataset_folder_base) / "gt_segmentations"),
                       str(destination), str(destination / "summary.json"), self.plans_manager.image_reader_writer_class(),
                       ".nii.gz", [1], ignore_label=None, num_processes=2, chill=True)
        finally:
            self.output_folder = original
            self._final_case = None


def inspect_inputs(input_root):
    from importlib.metadata import version
    from run_mri_approved_kaggle import protocol_context
    from pansegai.data.mri_governed_workflow import unique, verify_seal
    protocol, policy, dev, target = protocol_context(input_root)
    contract_path = unique(input_root, "mri_preprocessing_contract.json")
    if file_hash(protocol / "manifest.csv") != MANIFEST_HASH or file_hash(contract_path) != PREPROCESS_HASH:
        raise ValueError("MRI protocol/preprocessing does not match the reviewed baseline")
    artifact = contract_path.parent
    print("Verifying complete immutable preprocessing artifact...", flush=True)
    verify_seal(artifact, "artifact_integrity.json")
    contract = json.loads(contract_path.read_text())
    splits = json.loads((protocol / "splits_final.json").read_text())
    cases = {r["source_case_id"] for r in dev}
    verify_preprocessing_contract(contract, MANIFEST_HASH, cases, splits, version("nnunetv2"))
    folder = artifact / "nnUNet_preprocessed" / "Dataset902_PanSegAIMRIT2"
    if file_hash(folder / "nnUNetPlans.json") != PLAN_HASH:
        raise ValueError("Plan differs from the verified three-fold MRI baseline")
    plans = json.loads((folder / "nnUNetPlans.json").read_text())
    config = plans["configurations"]["3d_fullres"]
    dataset = json.loads((folder / "dataset.json").read_text())
    if (plans["image_reader_writer"] != "SimpleITKIO" or plans["transpose_forward"] != [0, 1, 2]
            or config["normalization_schemes"] != ["ZScoreNormalization"] or config["batch_size"] != 2
            or config["patch_size"] != [40, 192, 224] or dataset["labels"] != {"background": 0, "pancreas": 1}
            or target["mapping"] != {"0": 0, "1": 1} or len(cases) != 300
            or json.loads((folder / "splits_final.json").read_text()) != splits):
        raise ValueError("Reviewed MRI geometry/semantics/configuration mismatch")
    arrays = folder / config["data_identifier"]
    if ({p.stem for p in arrays.glob("*.pkl")} != cases
            or {p.stem for p in arrays.glob("*.b2nd") if not p.name.endswith("_seg.b2nd")} != cases
            or {p.name.removesuffix("_seg.b2nd") for p in arrays.glob("*_seg.b2nd")} != cases):
        raise ValueError("Preprocessing arrays contain missing, extra or locked cases")
    return protocol, contract_path, folder, plans, config, dataset, splits, {r["source_case_id"]: r for r in dev}


def inspect_exports(validation, folder, cases, output):
    from mri_z_analysis import evaluate_exports
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    metrics = evaluate_exports(validation, folder, cases, output / "independent_case_metrics.csv")
    reader = SimpleITKIO()
    for case in cases:
        mask, _ = reader.read_seg(str(validation / f"{case}.nii.gz"))
        with np.load(validation / f"{case}.npz") as archive:
            probabilities = archive["probabilities"]
        if (probabilities.shape != (2, *mask.shape[1:]) or not np.isfinite(probabilities).all()
                or probabilities.min() < -1e-6 or probabilities.max() > 1 + 1e-6
                or not np.allclose(probabilities.sum(axis=0), 1, atol=2e-4)
                or not np.array_equal(probabilities.argmax(axis=0), mask[0])):
            raise ValueError("Invalid native-grid MRI probability exports: " + case)
    return metrics


def run(args):
    from importlib.metadata import version
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    entered = time.monotonic()
    if args.fold != 2 or args.seed != 20261008 or args.arm not in ("Z_ACQUISITION", "CONTROL"):
        raise ValueError("Only the registered MRI fold-2 seed-20261008 pilot is authorised")
    if not torch.cuda.is_available() or version("nnunetv2") != "2.8.1" or version("batchgeneratorsv2") != "0.3.5":
        raise ValueError("Require CUDA, nnU-Net 2.8.1 and batchgeneratorsv2 0.3.5")
    if not math.isfinite(args.notebook_setup_seconds) or args.notebook_setup_seconds < 0:
        raise ValueError("Missing finite notebook setup timing")
    output = args.output_root
    if output.exists() or output.resolve().is_relative_to(args.input_root.resolve()):
        raise ValueError("Use a fresh writable output root outside immutable input")
    output.mkdir(parents=True)
    args.output_created = True
    protocol, contract_path, folder, plans, config, dataset, splits, rows = inspect_inputs(args.input_root)
    split = splits[2]
    if len(split["train"]) != 200 or len(split["val"]) != 100:
        raise ValueError("Expected frozen 200/100 MRI fold")
    if {rows[c]["dependency_group_id"] for c in split["train"]} & {rows[c]["dependency_group_id"] for c in split["val"]}:
        raise ValueError("MRI dependency groups cross this training/validation split")
    spacings = {}
    arrays = folder / config["data_identifier"]
    for case in split["train"]:
        with (arrays / f"{case}.pkl").open("rb") as handle:
            props = pickle.load(handle)  # Own hash-sealed preprocessing, not arbitrary uploads.
        spacings[case] = acquisition.native_spacing(props, plans["transpose_forward"]).tolist()
        if not len(props.get("class_locations", {}).get(1, [])):
            raise ValueError("Missing training foreground locations: " + case)
    policy = acquisition.derive_policy(spacings, split["train"], config["spacing"])
    workloads = {}
    for case in split["val"]:
        shape = blosc2.open(str(arrays / f"{case}.b2nd"), mode="r").shape[1:]
        workloads[case] = workload(shape, config["patch_size"])
    selected = select_cases(workloads, split["val"])
    binding = {"runtime_sha256": file_hash(__file__), "operator_sha256": file_hash(acquisition.__file__),
               "analysis_sha256": file_hash(Path(__file__).with_name("mri_z_analysis.py")),
               "manifest_sha256": MANIFEST_HASH, "preprocessing_sha256": PREPROCESS_HASH,
               "plan_sha256": PLAN_HASH, "policy": policy, "gpu": torch.cuda.get_device_name(0),
               "versions": {p: version(p) for p in ("torch", "nnunetv2", "batchgeneratorsv2", "numpy", "scipy")},
               "training_workers": 2, "export_workers": 2, "training_gpus": 1,
               "inference": {"mirroring": True, "tile_step_size": .5, "gaussian": True, "probabilities": True},
               "checkpoint_policy": "FINAL_EPOCH_100", "validation_postprocessing": "NONE"}
    if args.mode == "FULL":
        if args.approval is None:
            raise ValueError("FULL requires exact reviewed MRI smoke evidence")
        validate_approval(json.loads(args.approval.read_text()), binding, split, selected, workloads, args.arm, args.seed)
    local = output / "nnUNet_preprocessed" / folder.name
    local.mkdir(parents=True)
    # All sources are immutable. Only metadata is copied; arrays and references
    # are linked into a writable shell. No locked NIfTI are present in artifact.
    for path in folder.iterdir():
        if path.is_dir():
            (local / path.name).symlink_to(path.resolve(), target_is_directory=True)
        else:
            shutil.copy2(path, local / path.name)
    write_json(output / "augmentation_policy.json", policy)
    write_json(output / "timing_selection.json", {"selected_cases": selected, "workloads": workloads,
                "basis": "First ID, median and largest sliding-window workload; no outcome-based selection"})
    from mri_z_analysis import training_visibility_qc
    training_visibility_qc(folder, config, policy, output)
    import nnunetv2
    installed = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/PanSegAIMRIZAcquisition.py"
    if installed.exists() and file_hash(installed) != binding["runtime_sha256"]:
        raise ValueError("Stale MRI trainer installed; start a fresh saved session")
    shutil.copy2(__file__, installed)
    env = dict(os.environ, nnUNet_raw=str(output / "unused_raw"), nnUNet_preprocessed=str(local.parent),
               nnUNet_results=str(output / "nnUNet_results"), nnUNet_compile="true",
               OMP_NUM_THREADS="2", nnUNet_n_proc_DA="2", nnUNet_def_n_proc="2",
               PYTHONUNBUFFERED="1", MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="0",
               PANSEGAI_MRI_Z_MODE=args.mode, PANSEGAI_MRI_Z_ARM=args.arm,
               PANSEGAI_MRI_Z_SEED=str(args.seed), PANSEGAI_MRI_Z_POLICY=str(output / "augmentation_policy.json"),
               PANSEGAI_MRI_Z_SELECTION=str(output / "timing_selection.json"),
               PANSEGAI_MRI_Z_TIMING=str(output / "validation_timing.json"),
               PANSEGAI_MRI_Z_AUDIT=str(output / "augmentation_audit"))
    setup = args.notebook_setup_seconds + time.monotonic() - entered
    command = ["nnUNetv2_train", "902", "3d_fullres", "2", "-tr", TRAINER, "-p", "nnUNetPlans", "--npz", "-device", "cuda"]
    write_json(output / "run_intent.json", {"version": VERSION, "mode": args.mode, "arm": args.arm,
               "fold": 2, "seed": args.seed, "epochs": 5 if args.mode == "SMOKE" else 100,
               "binding": binding, "split": split, "selected_cases": selected,
               "setup_seconds": setup, "command": command, "locked_cases_used": 0})
    print("Starting real training; setup seconds:", round(setup, 1), flush=True)
    run_training(command, output / "training.log", env,
                5400 if args.mode == "SMOKE" else max(1, int(BUDGET - setup - 1800)))
    checkpoints = list((output / "nnUNet_results").rglob("checkpoint_final.pth"))
    if len(checkpoints) != 1:
        raise ValueError("Expected exactly one fresh final MRI checkpoint")
    checkpoint = checkpoints[0]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    expected_epochs = 5 if args.mode == "SMOKE" else 100
    if saved.get("current_epoch") != expected_epochs or saved.get("trainer_name") != TRAINER:
        raise ValueError("Incomplete/wrong MRI checkpoint")
    del saved
    cases = selected if args.mode == "SMOKE" else split["val"]
    metrics = inspect_exports(checkpoint.parent / "validation", folder, cases, output)
    audits = [json.loads(line) for p in (output / "augmentation_audit").glob("*.jsonl") for line in p.read_text().splitlines()]
    if (len(audits) < 256 or any(r["case_id"] not in split["train"] for r in audits)
            or (args.arm == "Z_ACQUISITION" and not any(r["actually_applied"] for r in audits))
            or (args.arm == "CONTROL" and any(r["actually_applied"] for r in audits))):
        raise ValueError("Training-only augmentation audit failed")
    write_json(output / "augmentation_audit_summary.json", {
        "recorded_decisions": len(audits), "applied": sum(r["actually_applied"] for r in audits),
        "eligible": sum(r["eligible"] for r in audits), "limit": "First 256 per worker, prefetch included; not full training census"})
    log = (output / "training.log").read_text()
    epochs = list(map(float, re.findall(r"Epoch time:\s*([0-9.]+)", log)))
    losses = re.findall(r"(?:train_loss|val_loss)\s+(\S+)", log)
    if len(epochs) != expected_epochs or len(losses) != 2 * expected_epochs or not all(math.isfinite(float(v)) for v in losses):
        raise ValueError("Missing/invalid epoch timings or finite training/validation losses")
    evidence = dict(status="MRI_Z_SMOKE_EXECUTION_PASS" if args.mode == "SMOKE" else "MRI_Z_FULL_EXECUTION_PASS",
                    version=VERSION, mode=args.mode, fold=2, arm=args.arm, seed=args.seed,
                    epochs=expected_epochs, binding=binding, split=split, validated_cases=cases,
                    workloads=workloads, locked_cases_used=0, native_exports_verified=True,
                    finite_training_verified=True, augmentation_audit_verified=True,
                    epoch_seconds=epochs, checkpoint_sha256=file_hash(checkpoint),
                    summary_sha256=file_hash(checkpoint.parent / "validation/summary.json"),
                    mean_dice=float(np.mean([r["dice"] for r in metrics])), improvement_proven=False)
    if args.mode == "SMOKE":
        timing = json.loads((output / "validation_timing.json").read_text())
        evidence.update(validation_timing=timing, capacity=project_capacity(epochs, timing, workloads, selected, setup))
    else:
        from mri_z_analysis import full_report
        full_report(metrics, rows, output, args.arm)
        evidence["case_metrics_sha256"] = file_hash(output / "case_metrics_with_centres.csv")
    total = args.notebook_setup_seconds + time.monotonic() - entered
    evidence["observed_notebook_seconds"] = total
    if args.mode == "FULL" and total > BUDGET:
        raise ValueError("Full job exceeded the 10-hour acceptance budget")
    write_json(output / "experiment_contract.json", evidence)
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["SMOKE", "FULL"], required=True)
    parser.add_argument("--arm", choices=["Z_ACQUISITION", "CONTROL"], default="Z_ACQUISITION")
    parser.add_argument("--fold", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--notebook-setup-seconds", type=float, required=True)
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args()
    def expired(signum, frame):
        raise TimeoutError("MRI saved worker exceeded the total 10-hour acceptance budget")
    if args.mode == "FULL":
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(max(1, int(BUDGET - args.notebook_setup_seconds)))
    try:
        run(args)
    except BaseException as error:
        if getattr(args, "output_created", False):
            write_json(args.output_root / "failure.json", {"status": "FAILED_NOT_ACCEPTED", "error": str(error)})
        raise
