#!/usr/bin/env python3
"""MRI fold worker embedded in Kaggle notebooks; frozen inputs stay read-only.

SMOKE uses the real fold training set for two standard epochs and validates one
held-out case. FULL starts afresh with the packaged 100-epoch trainer and all
held-out cases. A smoke model is never a formal checkpoint or OOF result.
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path


def verify_contract(contract, manifest_hash, cases, splits, nnunet_version):
    if (contract.get("status") != "PREPROCESSING_COMPLETE"
            or contract.get("protocol_manifest_sha256") != manifest_hash
            or contract.get("case_ids") != sorted(cases)
            or contract.get("splits") != splits
            or contract.get("nnunet_version") != nnunet_version
            or contract.get("source_verified") is not True):
        raise ValueError("Full preprocessing artifact does not match the frozen MRI protocol")
    for split in splits:
        if set(split["train"]) & set(split["val"]) or set(split["train"]) | set(split["val"]) != set(cases):
            raise ValueError("Frozen training/validation membership is invalid")


def budget_projection(epoch_seconds, validation_seconds, validation_cases):
    # Single-case timings are approximate. Reserve 25% training variation,
    # 50% validation variation, >=1h validation, and 30 minutes setup/headroom.
    return 1.25 * 100 * epoch_seconds + max(3600, 1.5 * validation_cases * validation_seconds) + 1800


def run(args):
    import torch
    from run_mri_approved_kaggle import protocol_context, run_command
    from pansegai.data.mri_governed_workflow import file_hash, unique, verify_seal, write_json
    if not torch.cuda.is_available():
        raise ValueError("Enable Kaggle CUDA GPU; CPU training is not an approved substitute")
    protocol, policy, dev, target = protocol_context(args.input_root)
    contract_path = unique(args.input_root, "mri_preprocessing_contract.json")
    artifact = contract_path.parent
    verify_seal(artifact, "artifact_integrity.json")
    contract = json.loads(contract_path.read_text())
    splits = json.loads((protocol / "splits_final.json").read_text())
    cases = {r["source_case_id"] for r in dev}
    verify_contract(contract, file_hash(protocol / "manifest.csv"), cases, splits, policy["nnunet_version"])
    if args.mode == "FULL":
        if not args.smoke_approval:
            raise ValueError("FULL requires this fold's reviewed smoke evidence")
        pilot = json.loads(args.smoke_approval.read_text())
        if (pilot.get("status") != "SMOKE_TRAINING_AND_ONE_CASE_VALIDATION_COMPLETE"
                or pilot.get("fold") != args.fold or pilot.get("epochs") != 2
                or pilot.get("nnUNet_compile") is not True
                or pilot.get("protocol_manifest_sha256") != file_hash(protocol / "manifest.csv")
                or pilot.get("preprocessing_contract_sha256") != file_hash(contract_path)
                or pilot.get("split") != splits[args.fold]
                or len(pilot.get("validated_case_ids", [])) != 1
                or not set(pilot["validated_case_ids"]).issubset(splits[args.fold]["val"])
                or not math.isfinite(pilot.get("projected_full_seconds_conservative", float("inf")))
                or pilot.get("projected_full_seconds_conservative", float("inf")) > 36000):
            raise ValueError("Smoke approval differs from these frozen inputs or exceeds the 10-hour target")
    dataset = contract["dataset_name"]
    if not re.fullmatch(r"Dataset902_PanSegAIMRIT2", dataset):
        raise ValueError("Wrong MRI dataset identity")
    folder = artifact / "nnUNet_preprocessed" / dataset
    if json.loads((folder / "splits_final.json").read_text()) != splits:
        raise ValueError("Preprocessed fold assignments changed")
    plans = json.loads((folder / "nnUNetPlans.json").read_text())
    config = plans["configurations"][policy["configuration"]]
    info = json.loads((folder / "dataset.json").read_text())
    if (info["numTraining"] != len(cases) or set(info["labels"].values()) != {0, 1}
            or config["normalization_schemes"] != ["ZScoreNormalization"]):
        raise ValueError("MRI dataset labels, count or normalisation mismatch")
    arrays = folder / config["data_identifier"]
    if {p.stem for p in arrays.glob("*.pkl")} != cases:
        raise ValueError("Preprocessed properties membership mismatch")
    data = {p.stem for p in arrays.glob("*.b2nd") if not p.name.endswith("_seg.b2nd")}
    seg = {p.name.removesuffix("_seg.b2nd") for p in arrays.glob("*_seg.b2nd")}
    if data != cases or seg != cases:
        raise ValueError("Expected complete nnU-Net 2.8.1 Blosc2 images and masks")
    if args.output_root.exists():
        raise ValueError("Use a fresh output root; previous outputs are evidence")
    args.output_root.mkdir(parents=True)
    output = args.output_root
    # Only small metadata is copied. Immutable b2nd arrays/reference files are
    # linked into a writable dataset shell, avoiding a second large disk copy.
    local = output / "nnUNet_preprocessed" / dataset
    local.mkdir(parents=True)
    for path in folder.iterdir():
        if path.is_dir():
            (local / path.name).symlink_to(path.resolve(), target_is_directory=True)
        elif path.is_file():
            shutil.copy2(path, local / path.name)
    results = output / "nnUNet_results"
    env = dict(os.environ, nnUNet_raw=str(artifact / "nnUNet_raw"),
               nnUNet_preprocessed=str(local.parent), nnUNet_results=str(results),
               nnUNet_compile="true", OMP_NUM_THREADS="2", nnUNet_n_proc_DA="2",
               MPLBACKEND="Agg", PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0")
    trainer = policy["trainer"]
    validation_cases = splits[args.fold]["val"]
    if args.mode == "SMOKE":
        import nnunetv2
        trainer = "PanSegAIMRISmoke2Epoch"
        # Inherit the official one-epoch initializer unchanged. Restrict ONLY
        # smoke validation; all training cases remain outside the held-out fold.
        code = '''import os, json, time
from pathlib import Path
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_1epoch
class PanSegAIMRISmoke2Epoch(nnUNetTrainer_1epoch):
    def initialize(self):
        # Two epochs separate compilation warm-up from steady-state throughput.
        # Full mode never uses this class: it uses the official 100-epoch trainer.
        self.num_epochs = 2
        return super().initialize()
    def do_split(self):
        train, val = super().do_split()
        case = os.environ["PANSEGAI_SMOKE_CASE"]
        if case not in val or case in train:
            raise ValueError("Smoke case must be held out of this fold")
        return train, [case]
    def perform_actual_validation(self, save_probabilities=False):
        start = time.monotonic()
        result = super().perform_actual_validation(save_probabilities)
        Path(os.environ["PANSEGAI_SMOKE_TIMING"]).write_text(json.dumps({"validation_seconds": time.monotonic()-start}))
        return result
'''
        module = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer" / f"{trainer}.py"
        module.write_text(code)
        env["PANSEGAI_SMOKE_CASE"] = sorted(validation_cases)[0]
        env["PANSEGAI_SMOKE_TIMING"] = str(output / "validation_timing.json")
        validation_cases = [env["PANSEGAI_SMOKE_CASE"]]
    write_json(output / "input_review.json", {
        "mode": args.mode, "fold": args.fold, "trainer": trainer,
        "train_cases": len(splits[args.fold]["train"]), "validation_cases": validation_cases,
        "protocol_manifest_sha256": file_hash(protocol / "manifest.csv"),
        "preprocessing_contract_sha256": file_hash(contract_path),
        "plan": config, "gpu": torch.cuda.get_device_name(0),
        "split_seed": policy["seed"], "split_seed_is_not_a_deterministic_training_guarantee": True})
    log = output / "training.log"
    started = time.monotonic()
    try:
        run_command(["nnUNetv2_train", str(policy["dataset_id"]), policy["configuration"],
                     str(args.fold), "-tr", trainer, "-p", "nnUNetPlans", "--npz", "-device", "cuda"],
                    log, env, 3600 if args.mode == "SMOKE" else min(30600, policy["training_timeout_seconds"]))
        checkpoint = unique(results, "checkpoint_final.pth")
        validation = checkpoint.parent / "validation"
        if {p.name.removesuffix(".nii.gz") for p in validation.glob("*.nii.gz")} != set(validation_cases):
            raise ValueError("Validation outputs do not match expected held-out membership")
        if {p.stem for p in validation.glob("*.npz")} != set(validation_cases):
            raise ValueError("Missing validation probability exports requested by --npz")
        summary = validation / "summary.json"
        if not summary.is_file():
            raise ValueError("Missing validation summary")
        # Only load our freshly generated checkpoint, never an untrusted upload.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        epochs = 2 if args.mode == "SMOKE" else 100
        if saved.get("current_epoch") != epochs or saved.get("trainer_name") != trainer:
            raise ValueError("Checkpoint epoch/trainer differs from the requested run")
        del saved
        import nibabel as nib
        import numpy as np
        for case in validation_cases:
            prediction = nib.load(str(validation / f"{case}.nii.gz"))
            reference = nib.load(str(folder / "gt_segmentations" / f"{case}.nii.gz"))
            values = np.asanyarray(prediction.dataobj)
            if prediction.shape != reference.shape or not np.allclose(prediction.affine, reference.affine, atol=1e-4) or not set(np.unique(values)).issubset({0, 1}):
                raise ValueError(f"Invalid prediction geometry/labels: {case}")
        text = log.read_text()
        timings = re.findall(r"Epoch time:\s*([0-9.]+)", text)
        projection = None
        if args.mode == "SMOKE":
            if not timings:
                raise ValueError("Missing epoch timing needed before full-run scheduling")
            epoch_seconds = float(timings[-1])
            validation_seconds = max(1, json.loads((output / "validation_timing.json").read_text())["validation_seconds"])
            projection = budget_projection(epoch_seconds, validation_seconds, len(splits[args.fold]["val"]))
        write_json(output / "mri_training_contract.json", {
            "status": "SMOKE_TRAINING_AND_ONE_CASE_VALIDATION_COMPLETE" if args.mode == "SMOKE" else "FOLD_TRAINING_AND_VALIDATION_COMPLETE",
            "mode": args.mode, "formal_training_ready": args.mode == "FULL", "fold": args.fold,
            "epochs": epochs, "trainer": trainer, "split": splits[args.fold],
            "nnUNet_compile": True,
            "validated_case_ids": validation_cases, "target_version": target["target_version"],
            "protocol_manifest_sha256": file_hash(protocol / "manifest.csv"),
            "preprocessing_contract_sha256": file_hash(contract_path),
            "checkpoint": str(checkpoint.relative_to(output)), "checkpoint_sha256": file_hash(checkpoint),
            "summary_sha256": file_hash(summary), "elapsed_seconds": time.monotonic() - started,
            "epoch_seconds": float(timings[-1]) if timings else None,
            "one_case_validation_seconds": validation_seconds if args.mode == "SMOKE" else None,
            "projected_full_seconds_conservative": projection,
            "projected_total_budget_seconds": 36000,
            "training_stage_timeout_seconds": 30600,
            "projection_within_10h_budget": projection <= 36000 if projection is not None else None,
            "worker_sha256": file_hash(Path(__file__)), "locked_cases_used": 0})
    except Exception as error:
        write_json(output / "workflow_failure.json", {"status": "FAILED_NOT_COMPLETE", "message": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--mode", choices=["SMOKE", "FULL"], required=True)
    parser.add_argument("--smoke-approval", type=Path)
    run(parser.parse_args())
