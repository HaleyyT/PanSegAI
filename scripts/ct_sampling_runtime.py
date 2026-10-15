"""CT E2: train-only foreground patch sampling, without E1 or Tversky.

Reuses E1's input integrity checks and independent evaluation, NOT its image
degradation or spacing-aware dataset. The original E1 implementation is intact.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import random
import re
import shutil
import signal
import subprocess
import time

import numpy as np
import torch
import ct_resolution_runtime as integrity
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_100epochs
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter

VERSION = "ct_foreground_sampling_e2_v1"
TRAINER = "PanSegAICTSampling100"
FULL_BUDGET_SECONDS = 36000  # 10 hours, including validation; not a guarantee.


def sampling_policy(batch_size, arm):
    if arm not in ("SAMPLING", "CONTROL") or batch_size < 1:
        raise ValueError("Invalid sampling arm/batch size")
    baseline = (batch_size - round(batch_size * (1 - .33))) / batch_size
    return {"version": VERSION, "arm": arm, "batch_size": batch_size,
            "training_probability": .67 if arm == "SAMPLING" else .33,
            "training_probabilistic": arm == "SAMPLING",
            "expected_forced_foreground_fraction": .67 if arm == "SAMPLING" else baseline,
            "baseline_effective_forced_fraction": baseline,
            "validation_probability": .33, "validation_probabilistic": False,
            "random_patches_can_also_contain_foreground": True,
            "new_resolution_augmentation": False, "loss_changed": False}


def validate_smoke(smoke, fold, arm, seed, binding, split):
    expected = {"status": "SMOKE_TRAIN_AND_ONE_CASE_VALIDATION_PASS",
                "version": VERSION, "mode": "SMOKE", "epochs": 2,
                "fold": fold, "arm": arm, "seed": seed, "binding": binding,
                "split": split, "validated_cases": split["val"][:1],
                "locked_cases_used": 0, "prediction_geometry_and_metrics_verified": True}
    if any(smoke.get(k) != v for k, v in expected.items()):
        raise ValueError("Smoke evidence does not match this code, input, seed, arm and fold")
    timing = smoke.get("validation_timing", {})
    if not timing.get("warm_same_patient_metrics_unchanged") or timing.get("unique_held_out_cases") != 1:
        raise ValueError("Missing same-case warm validation benchmark")
    projected = integrity.project_full_runtime(max(smoke["epoch_seconds"]), timing, len(split["val"]))
    if projected > FULL_BUDGET_SECONDS:
        raise ValueError(f"Projected runtime {projected / 3600:.2f}h exceeds the 10h gate; review resources, do not bypass")


def baseline_preflight(input_root, fold, folder, split, full, table_path=None):
    """Verify the comparator without writing to immutable Kaggle inputs.

    Full independent verification produces a CSV. Its destination must be an
    explicit working-output path; the evaluator's default is beside its input.
    """
    if full:
        if table_path is None or Path(table_path).resolve().is_relative_to(input_root.resolve()):
            raise ValueError("Baseline verification requires a CSV output path outside the input root")
    candidates = []
    for path in input_root.rglob(f"fold_{fold}_run_contract.json"):
        contract = json.loads(path.read_text())
        if (contract.get("trainer") == "nnUNetTrainer_100epochs"
                and contract.get("frozen_manifest_sha256") == integrity.MANIFEST_HASH
                and contract.get("preprocessing_contract_sha256") == integrity.PREPROCESS_HASH):
            candidates.append((path, contract))
    if len(candidates) != 1:
        raise ValueError("Attach exactly one same-fold merged historical baseline output")
    path, contract = candidates[0]
    if (contract.get("status") != "PASS" or contract.get("fold") != fold
            or contract.get("planned_training_epochs") != 100
            or contract.get("locked_internal_case_count_used") != 0
            or contract.get("validation_case_count") != len(split["val"])):
        raise ValueError("Historical baseline is not a completed same-fold 100-epoch development run")
    validation = path.parent / contract["validation_relative_path"]
    if integrity.file_hash(validation / "summary.json") != contract["validation_summary_sha256"]:
        raise ValueError("Historical baseline summary checksum mismatch")
    if full:
        integrity.validate_predictions(validation, folder, split["val"], table_path=table_path)
    return {"contract_sha256": integrity.file_hash(path),
            "validation_summary_sha256": contract["validation_summary_sha256"]}


def verify_training_foreground(folder, config, training_cases):
    # These pickles belong to the hash-bound preprocessing artifact, not uploads
    # from arbitrary untrusted users. Check only TRAINING sampling metadata.
    for case in training_cases:
        with (folder / config["data_identifier"] / f"{case}.pkl").open("rb") as handle:
            properties = pickle.load(handle)
        locations = properties.get("class_locations", {}).get(1)
        if locations is None or not len(locations):
            raise ValueError(f"No pancreas foreground sampling locations for {case}; review, do not silently fall back")


class AuditedSamplingLoader(nnUNetDataLoader):
    """Record actual crop requests, not a claim every random crop is background.

    Each worker records its first 256 decisions only (prefetch included). This
    checks that the intervention runs; it is not an exhaustive epoch census.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._original_decision = self.get_do_oversample
        self.get_do_oversample = self.audited_decision
        self._audit_count = 0

    def audited_decision(self, sample_idx):
        forced = bool(self._original_decision(sample_idx))
        if self._audit_count < 256 and os.environ.get("PANSEGAI_CT_SAMPLING_AUDIT"):
            root = Path(os.environ["PANSEGAI_CT_SAMPLING_AUDIT"])
            root.mkdir(parents=True, exist_ok=True)
            with (root / f"worker_{os.getpid()}.jsonl").open("a") as handle:
                handle.write(json.dumps({"sample_idx": int(sample_idx), "force_foreground": forced,
                                        "probability": self.oversample_foreground_percent}) + "\n")
        self._audit_count += 1
        return forced


class PanSegAICTSampling100(integrity.PanSegAICTResolution100):
    """Reuse held-out split/warm timing only; all E1 data transforms are bypassed."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        # Literal signature is required for nnU-Net checkpoint init_args.
        nnUNetTrainer_100epochs.__init__(self, plans, configuration, fold, dataset_json, device)
        if os.environ["PANSEGAI_CT_MODE"] == "SMOKE":
            self.num_epochs = 2
        seed = int(os.environ["PANSEGAI_CT_SEED"])
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        self.print_to_log_file("E2 train-only sampling; seed", seed, "worker nondeterminism remains")

    # Do not inherit E1's degradation or spacing-aware training dataset.
    get_training_transforms = staticmethod(nnUNetTrainer.get_training_transforms)
    get_tr_and_val_datasets = nnUNetTrainer.get_tr_and_val_datasets

    def get_dataloaders(self):
        """Pinned v2.8.1 loader construction; only dl_tr sampling differs.

        Explicit dl_val settings prevent accidentally altering validation
        cropping. Altering a live multiprocess loader after startup is unsafe.
        """
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch = self.configuration_manager.patch_size
        scales = self._get_deep_supervision_scales()
        rotation, dummy, initial, mirrors = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        common = dict(is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
                      regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
                      ignore_label=self.label_manager.ignore_label)
        tr_transform = self.get_training_transforms(patch, rotation, scales, mirrors, dummy,
                            use_mask_for_norm=self.configuration_manager.use_mask_for_norm, **common)
        val_transform = self.get_validation_transforms(scales, **common)
        tr, val = self.get_tr_and_val_datasets()
        policy = sampling_policy(self.batch_size, os.environ["PANSEGAI_CT_ARM"])
        self.print_to_log_file("Sampling contract", policy)
        dl_tr = AuditedSamplingLoader(tr, self.batch_size, initial, patch, self.label_manager,
                        oversample_foreground_percent=policy["training_probability"],
                        probabilistic_oversampling=policy["training_probabilistic"], transforms=tr_transform)
        dl_val = nnUNetDataLoader(val, self.batch_size, patch, patch, self.label_manager,
                        oversample_foreground_percent=.33, probabilistic_oversampling=False, transforms=val_transform)
        processes = get_allowed_n_proc_DA()
        if processes == 0:
            train_gen = SingleThreadedAugmenter(dl_tr, None)
            val_gen = SingleThreadedAugmenter(dl_val, None)
        else:
            train_gen = NonDetMultiThreadedAugmenter(dl_tr, None, num_processes=processes,
                        num_cached=max(6, processes // 2), seeds=None, pin_memory=self.device.type == "cuda", wait_time=.002)
            val_gen = NonDetMultiThreadedAugmenter(dl_val, None, num_processes=max(1, processes // 2),
                        num_cached=max(3, processes // 4), seeds=None, pin_memory=self.device.type == "cuda", wait_time=.002)
        next(train_gen); next(val_gen)
        return train_gen, val_gen


def run(args):
    from importlib.metadata import version
    if version("nnunetv2") != "2.8.1" or version("batchgeneratorsv2") != "0.3.5":
        raise ValueError("Use pinned nnU-Net 2.8.1 / batchgeneratorsv2 0.3.5")
    if not torch.cuda.is_available():
        raise ValueError("Enable CUDA GPU before the training smoke")
    folder, plans, config, info, splits, manifest, source_contract = integrity.inspect_inputs(args.input_root)
    split = splits[args.fold]
    verify_training_foreground(folder, config, split["train"])
    policy = sampling_policy(int(config["batch_size"]), args.arm)
    output = args.output_root
    if output.exists():
        raise ValueError("Use a fresh output directory; no checkpoint reuse")
    output.mkdir(parents=True)
    args.output_created = True
    baseline = baseline_preflight(args.input_root, args.fold, folder, split, args.mode == "FULL",
                                  table_path=output / "baseline_independent_case_metrics.csv")
    binding = {"runtime_sha256": integrity.file_hash(__file__),
               "integrity_helper_sha256": integrity.file_hash(integrity.__file__),
               "manifest_sha256": integrity.file_hash(manifest),
               "preprocessing_sha256": integrity.file_hash(source_contract),
               "plans_sha256": integrity.PLAN_HASH, "policy": policy, "historical_baseline": baseline,
               "gpu": torch.cuda.get_device_name(0),
               "versions": {p: version(p) for p in ["torch", "nnunetv2", "batchgeneratorsv2", "numpy", "scipy"]}}
    if args.mode == "FULL":
        if not args.smoke_approval:
            raise ValueError("FULL requires a reviewed passing smoke contract")
        validate_smoke(json.loads(args.smoke_approval.read_text()), args.fold, args.arm, args.seed, binding, split)
    integrity.write_json(output / "sampling_policy.json", policy)
    # Reuse read-only training arrays, but write local metadata and frozen split.
    local = output / "nnUNet_preprocessed" / folder.name; local.mkdir(parents=True)
    cases = split["val"][:1] if args.mode == "SMOKE" else split["val"]
    for path in folder.iterdir():
        if path.name == "gt_segmentations":
            integrity.write_reference_shell(path, local / path.name, cases, info["file_ending"])
        elif path.is_dir():
            (local / path.name).symlink_to(path.resolve(), target_is_directory=True)
        else:
            shutil.copy2(path, local / path.name)
    import nnunetv2
    module = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/PanSegAICTSamplingE2.py"
    if module.exists() and integrity.file_hash(module) != binding["runtime_sha256"]:
        raise ValueError("Custom trainer differs; start a clean Kaggle session")
    shutil.copy2(__file__, module)
    results = output / "nnUNet_results"
    env = dict(os.environ, nnUNet_raw=str(output / "unused_raw"), nnUNet_preprocessed=str(local.parent),
               nnUNet_results=str(results), nnUNet_compile="true", OMP_NUM_THREADS="2",
               nnUNet_n_proc_DA="2", nnUNet_n_proc_export="2", MPLBACKEND="Agg",
               PANSEGAI_CT_MODE=args.mode, PANSEGAI_CT_ARM=args.arm, PANSEGAI_CT_SEED=str(args.seed),
               PANSEGAI_CT_SMOKE_CASE=cases[0], PANSEGAI_CT_VALIDATION_TIMING=str(output / "validation_timing.json"),
               PANSEGAI_CT_SAMPLING_AUDIT=str(output / "sampling_audit"),
               PYTHONPATH=str(Path(__file__).parent) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0")
    command = ["nnUNetv2_train", "901", "3d_fullres", str(args.fold), "-tr", TRAINER, "-p", "nnUNetPlans", "-device", "cuda"]
    integrity.write_json(output / "run_intent.json", dict(version=VERSION, mode=args.mode, fold=args.fold,
            arm=args.arm, seed=args.seed, split=split, binding=binding, command=command,
            gpu=torch.cuda.get_device_name(0), epochs=2 if args.mode == "SMOKE" else 100,
            versions={p: version(p) for p in ["torch", "nnunetv2", "batchgeneratorsv2", "numpy", "scipy"]},
            limits="Historical baseline seed unknown; multiprocessing nondeterminism; no clinical/generalisation claim"))
    start = time.monotonic(); log_path = output / "training.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=3600 if args.mode == "SMOKE" else FULL_BUDGET_SECONDS)
        except BaseException as exc:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL); process.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise RuntimeError("Runtime guard reached; incomplete outputs are not accepted") from exc
            raise
    if code:
        raise RuntimeError("Training failed; inspect training.log, do not promote smoke")
    checkpoint = results / folder.name / f"{TRAINER}__nnUNetPlans__3d_fullres" / f"fold_{args.fold}" / "checkpoint_final.pth"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)  # Our freshly generated checkpoint only.
    epochs = 2 if args.mode == "SMOKE" else 100
    if saved["current_epoch"] != epochs or saved["trainer_name"] != TRAINER:
        raise ValueError("Final trainer/epoch mismatch")
    del saved
    metrics = integrity.validate_predictions(checkpoint.parent / "validation", folder, cases, output / "independent_case_metrics.csv")
    audits = [json.loads(line) for path in (output / "sampling_audit").glob("*.jsonl") for line in path.read_text().splitlines()]
    if len(audits) < 16 or {r["force_foreground"] for r in audits} != {True, False}:
        raise ValueError("Missing evidence of both forced and random training crops")
    if any(r["probability"] != policy["training_probability"] for r in audits):
        raise ValueError("Actual sampler does not match declared policy")
    audit_summary = {"sampled_prefetch_decisions": len(audits),
                     "observed_forced_fraction": sum(r["force_foreground"] for r in audits) / len(audits),
                     "limit": "First 256 decisions per worker; includes prefetch, not a full epoch census"}
    integrity.write_json(output / "sampling_audit_summary.json", audit_summary)
    times = [float(x) for x in re.findall(r"Epoch time:\s*([0-9.]+)", log_path.read_text())]
    if len(times) != epochs:
        raise ValueError("Missing epoch completion/timing evidence")
    timing = json.loads((output / "validation_timing.json").read_text())
    evidence = dict(status="SMOKE_TRAIN_AND_ONE_CASE_VALIDATION_PASS" if args.mode == "SMOKE" else "FULL_FOLD_TRAIN_AND_VALIDATION_PASS",
            version=VERSION, mode=args.mode, fold=args.fold, arm=args.arm, seed=args.seed, epochs=epochs,
            binding=binding, split=split, validated_cases=cases, locked_cases_used=0,
            prediction_geometry_and_metrics_verified=True, epoch_seconds=times, validation_timing=timing,
            checkpoint_sha256=integrity.file_hash(checkpoint), validation_summary_sha256=integrity.file_hash(checkpoint.parent / "validation/summary.json"),
            elapsed_seconds=time.monotonic() - start, mean_dice=float(np.mean([r["dice"] for r in metrics])),
            sampling_audit=audit_summary, quality_improvement_proven=False)
    if args.mode == "SMOKE":
        evidence["projected_full_seconds_conservative"] = integrity.project_full_runtime(max(times), timing, len(split["val"]))
        evidence["full_runtime_gate_pass"] = evidence["projected_full_seconds_conservative"] <= FULL_BUDGET_SECONDS
    else:
        evidence["paired_comparison"] = integrity.paired_analysis(args.input_root, folder, plans, config, split,
                            args.fold, checkpoint.parent / "validation", metrics, output)
        report = output / "Result_Interpretation.md"
        report.write_text(report.read_text().replace("# E1:", "# E2 foreground sampling:"))
    integrity.write_json(output / "experiment_contract.json", evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2], default=2)
    parser.add_argument("--mode", choices=["SMOKE", "FULL"], default="SMOKE")
    parser.add_argument("--arm", choices=["SAMPLING", "CONTROL"], default="SAMPLING")
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--smoke-approval", type=Path)
    args = parser.parse_args()
    def stop_requested(signum, frame):
        raise KeyboardInterrupt("Notebook stop requested; shutting down training workers")
    signal.signal(signal.SIGTERM, stop_requested)
    try:
        run(args)
    except Exception as exc:
        if getattr(args, "output_created", False):
            integrity.write_json(args.output_root / "failure.json", {"status": "FAILED_NOT_ACCEPTED", "error": str(exc)})
        raise
