"""CT-only sequential training/checkpoint/evaluation; no remote submission API.

This is a new execution protocol, not a reinterpretation of the failed original
10-hour END-TO-END gate. Both full stages have separate 10-hour session gates.
The unchanged base trainer supplies the scientific training/inference recipe.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import time

import blosc2
import torch
import appearance_augmentation_runtime as base
import bounded_appearance_augmentation as appearance

VERSION = "ct_appearance_sequential_v1"
TRAINER = "PanSegAICTAppearanceStaged100"
SESSION_LIMIT = 36000
RESERVE = 1800
write_json, sha = base.write_json, base.sha


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def stage_capacity(epoch_seconds, timing, workloads, selected, training_setup, evaluation_setup):
    """Retain the old failed gate; add explicit per-session projections."""
    original = base.mri_inputs.project_capacity(epoch_seconds, timing, workloads, selected, training_setup)
    a = training_setup + original["training_allowance_seconds"] + RESERVE
    b = evaluation_setup + original["validation_allowance_seconds"] + RESERVE
    return dict(original_end_to_end_gate=original, training_setup_seconds=training_setup,
                evaluation_setup_seconds=evaluation_setup, training_stage_seconds=a,
                evaluation_stage_seconds=b, combined_seconds=a + b,
                per_stage_runtime_gate_pass=a <= SESSION_LIMIT and b <= SESSION_LIMIT,
                budget_semantics="36000 seconds PER NOTEBOOK, not end-to-end")


def quota_gate(quota, required_seconds, now=None):
    """Session-hour quota: separate from the old conservative 2x policy.

    A fresh account snapshot must explicitly reserve remaining work of other
    active jobs. The observed account rate is approximately one quota hour per
    T4x2 session hour; this is not a promise about future quota accounting.
    """
    now = now or datetime.now(timezone.utc)
    try:
        age = (now - datetime.fromisoformat(quota["checked_at_utc"].replace("Z", "+00:00"))).total_seconds()
        remaining, reserved = quota["remaining_gpu_hours"], quota["reserved_active_gpu_hours"]
        valid = (quota["source"] == "official_kaggle_quota" and quota["account"] == "haleyyt"
                 and quota["quota_policy"] == "observed_t4x2_session_hours_v1"
                 and quota.get("active_allocations_verified") is True
                 and 0 <= age <= 21600
                 and all(math.isfinite(x) and x >= 0 for x in (remaining, reserved, required_seconds))
                 and remaining - reserved >= required_seconds / 3600 + 2)
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("Fresh official account quota, active-work reservations and two-hour headroom required")


def approve_full(pilot, review, binding, split, selected, workloads):
    expected = dict(status="CT_APPEARANCE_STAGED_PILOT_PASS", version=VERSION, mode="PILOT",
                    modality="CT", arm="APPEARANCE", fold=2, seed=base.SEED, epochs=5,
                    binding=binding, split=split, validated_cases=selected, workloads=workloads,
                    checkpoint_transfer_verified=True, locked_cases_used=0)
    if any(pilot.get(k) != v for k, v in expected.items()):
        raise ValueError("Require this exact new staged five-epoch pilot; old smoke cannot approve staged FULL")
    capacity = stage_capacity(pilot["epoch_seconds"], pilot["validation_timing"], workloads, selected,
                              pilot["capacity"]["training_setup_seconds"], pilot["capacity"]["evaluation_setup_seconds"])
    if capacity != pilot["capacity"] or not capacity["per_stage_runtime_gate_pass"]:
        raise ValueError("Sequential runtime admission failed")
    if (review.get("status") != "CT_APPEARANCE_STAGED_PILOT_REVIEW_PASS"
            or review.get("canonical_contract_sha256") != canonical_sha(pilot)
            or review.get("qc_index_sha256") != pilot.get("qc_index_sha256")
            or not review.get("reviewer") or not review.get("reviewed_at_utc")
            or any(review.get(k) is not True for k in ("visual_qc_accepted", "exports_independently_verified",
                                                      "checkpoint_transfer_verified", "duplicate_check_completed"))):
        raise ValueError("Require an independent visual/export/checkpoint review of this new staged pilot")
    return capacity


class PanSegAICTAppearanceStaged100(base.PanSegAIBoundedAppearance100):
    def perform_actual_validation(self, save_probabilities=True):
        if os.environ["PANSEGAI_CT_STAGE"] == "TRAIN":
            # Online validation remains in the unchanged training loop. Only
            # final whole-volume inference is deferred to the second session.
            write_json(Path(self.output_folder) / "final_inference_deferred.json",
                       dict(stage="TRAIN", final_inference_executed=False, online_validation_unchanged=True))
            return
        if os.environ["PANSEGAI_CT_STAGE"] != "EVALUATE":
            raise ValueError("Unknown CT stage")
        return super().perform_actual_validation(True)


def verify_checkpoint(path, epochs):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if (saved.get("current_epoch") != epochs or saved.get("trainer_name") != TRAINER
            or not saved.get("network_weights")
            or any(not torch.isfinite(t).all() for t in saved["network_weights"].values())):
        raise ValueError("Wrong/incomplete/nonfinite sequential checkpoint")
    return sha(path)


def export_transfer(results, checkpoint, output):
    """Small explicit allow-list; no dataset, reference masks or symlinks."""
    package = output / "transfer_model"
    relative = checkpoint.relative_to(results)
    chosen = [checkpoint, checkpoint.parent / "initialisation.json", checkpoint.parent / "dataloader_scope.json",
              checkpoint.parent / "final_inference_deferred.json",
              checkpoint.parent.parent / "plans.json", checkpoint.parent.parent / "dataset.json"]
    inventory = {}
    for path in chosen:
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing/unsafe required checkpoint handover file: " + str(path))
        name = str(path.relative_to(results))
        destination = package / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        inventory[name] = sha(destination)
    return dict(files=inventory, checkpoint=str(relative), checkpoint_sha256=sha(checkpoint))


def verify_transfer(contract_path, expected_sha, binding, split, mode):
    if not expected_sha or sha(contract_path) != expected_sha:
        raise ValueError("Exact independently selected stage-A contract hash required")
    record = json.loads(contract_path.read_text())
    if (record.get("status") != "CT_APPEARANCE_TRAIN_STAGE_PASS" or record.get("version") != VERSION
            or record.get("mode") != mode or record.get("epochs") != (5 if mode == "PILOT" else 100)
            or record.get("binding") != binding or record.get("split") != split
            or record.get("stage") != "TRAIN" or record.get("final_inference_executed") is not False):
        raise ValueError("Training handover scope/source/inputs do not match evaluation")
    package = contract_path.parent / "transfer_model"
    index = record["transfer"]["files"]
    files = {str(p.relative_to(package)) for p in package.rglob("*") if p.is_file()}
    if files != set(index) or any(p.is_symlink() for p in package.rglob("*")):
        raise ValueError("Handover file inventory changed")
    for name, expected in index.items():
        path = (package / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(package.resolve()) or sha(path) != expected:
            raise ValueError("Handover path/checksum failed")
    checkpoint = record["transfer"]["checkpoint"]
    if checkpoint not in index or index[checkpoint] != record["transfer"]["checkpoint_sha256"]:
        raise ValueError("Final checkpoint is not hash-bound to the transfer inventory")
    verify_checkpoint(package / checkpoint, record["epochs"])
    return record, package


def check_training(output, checkpoint, epochs, split):
    checkpoint_hash = verify_checkpoint(checkpoint, epochs)
    scope = json.loads((checkpoint.parent / "dataloader_scope.json").read_text())
    if (scope["training_cases"] != sorted(split["train"]) or scope["validation_cases"] != sorted(split["val"])
            or "BoundedAppearanceTransform" in scope["validation_transform"]
            or not (checkpoint.parent / "final_inference_deferred.json").is_file()
            or (checkpoint.parent / "validation").exists()):
        raise ValueError("Training/online-validation/deferred-inference scope mismatch")
    audits = [json.loads(line) for p in (output / "augmentation_audit").glob("*.jsonl") for line in p.read_text().splitlines()]
    if (len(audits) < 256 or not any(r["actually_applied"] for r in audits)
            or any(r["labels_sha256_before"] != r["labels_sha256_after"]
                   or r["maximum_absolute_delta"] > r["bound"] + 2e-6 * max(1., r["robust_span"]) for r in audits)):
        raise ValueError("Augmentation/padding/label audit failed")
    log = (output / "training.log").read_text()
    timings = list(map(float, re.findall(r"Epoch time:\s*([0-9.]+)", log)))
    losses = re.findall(r"(?:train_loss|val_loss)\s+(\S+)", log)
    if len(timings) != epochs or len(losses) != 2 * epochs or not all(math.isfinite(float(x)) for x in [*timings, *losses]):
        raise ValueError("Missing finite epoch/train-and-validation loss records")
    write_json(output / "augmentation_audit_summary.json", dict(decisions=len(audits), applied=sum(r["actually_applied"] for r in audits),
               labels_unchanged=True, validation_unaugmented=True, exhaustive_epoch_or_case_census=False))
    initial = json.loads((checkpoint.parent / "initialisation.json").read_text())
    return dict(epoch_seconds=timings, checkpoint_sha256=checkpoint_hash,
                initial_state_sha256=initial["initial_state_sha256"])


def run_stage(args):
    started = time.monotonic()
    if not math.isfinite(args.notebook_setup_seconds) or args.notebook_setup_seconds < 0:
        raise ValueError("Invalid setup time")
    if not torch.cuda.is_available() or version("nnunetv2") != "2.8.1" or version("batchgeneratorsv2") != "0.3.5":
        raise ValueError("Require the unchanged pinned CUDA environment")
    output = args.output_root
    if output.exists() or output.resolve().is_relative_to(args.input_root.resolve()):
        raise ValueError("Require fresh output outside immutable inputs")
    output.mkdir(parents=True)
    folder, plans, config, dataset, split, hashes, metadata = base.inspect_data(args.input_root, "CT")
    index = json.loads(Path(__file__).with_name("embedded_source_hashes.json").read_text())
    if any(sha(Path(__file__).with_name(n)) != h for n, h in index.items()):
        raise ValueError("Embedded implementation changed")
    workloads = {c: base.mri_inputs.workload(blosc2.open(str(folder / config["data_identifier"] / f"{c}.b2nd"), mode="r").shape[1:], config["patch_size"]) for c in split["val"]}
    selected = base.mri_inputs.select_cases(workloads, split["val"])
    epochs = 5 if args.mode == "PILOT" else 100
    cases = selected if args.mode == "PILOT" else split["val"]
    settings = appearance.policy("CT")
    binding = dict(source_sha256=index, inputs=hashes, policy=settings,
                   gpu=torch.cuda.get_device_name(0), visible_gpu_count=torch.cuda.device_count(),
                   versions={p: version(p) for p in ("torch", "nnunetv2", "batchgeneratorsv2", "numpy", "scipy", "nibabel", "blosc2", "SimpleITK")},
                   training_workers=2, export_workers=2, training_gpus=1, stock_sampler=True,
                   inference=dict(mirroring=True, tile_step=.5, gaussian=True, native_probabilities=True, postprocessing="NONE"),
                   full_epochs=100, updates_per_epoch=250, checkpoint="FINAL", resume=False,
                   trainer=TRAINER, final_inference_deferred_only=True)
    capacity = None
    if args.mode == "FULL":
        if any(p is None for p in (args.approval, args.review, args.quota)):
            raise ValueError("FULL requires new staged pilot/review/quota; not original smoke")
        capacity = approve_full(json.loads(args.approval.read_text()), json.loads(args.review.read_text()),
                                binding, split, selected, workloads)
        # Stage A must afford BOTH future stages, not strand a checkpoint.
        required = capacity["combined_seconds"] if args.stage == "TRAIN" else capacity["evaluation_stage_seconds"]
        quota_gate(json.loads(args.quota.read_text()), required)
    local = output / "nnUNet_preprocessed" / folder.name
    local.mkdir(parents=True)
    for path in folder.iterdir():
        if path.name == "gt_segmentations":
            continue
        if path.is_dir():
            base.stage_directory(path, local / path.name)
        else:
            shutil.copy2(path, local / path.name)
    base.stage_references(folder / "gt_segmentations", local / "gt_segmentations", split["val"], ".nii.gz")
    write_json(output / "frozen_split.json", split)
    write_json(output / "timing_selection.json", dict(selected_cases=selected, workloads=workloads))
    import nnunetv2
    installed = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/PanSegAICTAppearanceStaged.py"
    if installed.exists() and sha(installed) != sha(__file__):
        raise ValueError("Stale staged trainer; require a fresh session")
    shutil.copy2(__file__, installed)
    results = output / "nnUNet_results"
    transfer, transfer_root = None, None
    if args.stage == "EVALUATE":
        if args.training_contract is None:
            raise ValueError("Evaluation requires the exact completed training handover")
        transfer, transfer_root = verify_transfer(args.training_contract, args.training_contract_sha256, binding, split, args.mode)
        for name in transfer["transfer"]["files"]:
            target = results / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(transfer_root / name, target)
    qc_hash = base.training_qc(folder, config, split, settings, output) if args.stage == "TRAIN" else transfer["qc_index_sha256"]
    env = dict(os.environ, nnUNet_raw=str(output / "unused_raw"), nnUNet_preprocessed=str(local.parent),
               nnUNet_results=str(results), nnUNet_compile="true", OMP_NUM_THREADS="2",
               nnUNet_n_proc_DA="2", nnUNet_def_n_proc="2", PYTHONUNBUFFERED="1", MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="0",
               PANSEGAI_AP_MODE="SMOKE" if args.mode == "PILOT" else "FULL", PANSEGAI_AP_MODALITY="CT", PANSEGAI_AP_ARM="APPEARANCE",
               PANSEGAI_CT_STAGE=args.stage, PANSEGAI_AP_AUDIT=str(output / "augmentation_audit"),
               PANSEGAI_AP_SPLIT=str(output / "frozen_split.json"), PANSEGAI_AP_SELECTION=str(output / "timing_selection.json"),
               PANSEGAI_AP_TIMING=str(output / "validation_timing.json"))
    command = ["nnUNetv2_train", "901", "3d_fullres", "2", "-tr", TRAINER, "-p", "nnUNetPlans", "--npz", "-device", "cuda"]
    if args.stage == "EVALUATE":
        command += ["--val"]  # NEVER --c or pretrained weights; no optimiser step.
    setup = args.notebook_setup_seconds + time.monotonic() - started
    if capacity:
        allowance = capacity["original_end_to_end_gate"]["training_allowance_seconds" if args.stage == "TRAIN" else "validation_allowance_seconds"]
        if setup + allowance + RESERVE > SESSION_LIMIT:
            raise ValueError("Measured setup leaves insufficient per-stage session margin")
    write_json(output / "run_intent.json", dict(version=VERSION, mode=args.mode, stage=args.stage, arm="APPEARANCE", modality="CT",
               fold=2, seed=base.SEED, epochs=epochs, split=split, binding=binding, setup_seconds=setup,
               command=command, final_export_cases=[] if args.stage == "TRAIN" else cases, locked_cases_used=0,
               training_contract_sha256=args.training_contract_sha256 if transfer else None))
    log = output / ("training.log" if args.stage == "TRAIN" else "evaluation.log")
    timeout = 6000 if args.mode == "PILOT" else int(SESSION_LIMIT - setup - RESERVE)
    base.mri_inputs.run_training(command, log, env, timeout)
    checkpoints = list(results.rglob("checkpoint_final.pth"))
    if len(checkpoints) != 1:
        raise ValueError("Expected exactly one final checkpoint")
    checkpoint = checkpoints[0]
    evidence = dict(version=VERSION, mode=args.mode, stage=args.stage, modality="CT", arm="APPEARANCE", fold=2,
                    seed=base.SEED, epochs=epochs, binding=binding, split=split, workloads=workloads,
                    case_metadata=metadata, locked_cases_used=0, qc_index_sha256=qc_hash, setup_seconds=setup,
                    improvement_proven=False, budget_semantics="10 hours per notebook; NOT 10 hours end-to-end")
    if args.stage == "TRAIN":
        evidence.update(status="CT_APPEARANCE_TRAIN_STAGE_PASS", final_inference_executed=False,
                        **check_training(output, checkpoint, epochs, split))
        evidence["transfer"] = export_transfer(results, checkpoint, output)
    else:
        checkpoint_hash = verify_checkpoint(checkpoint, epochs)
        if checkpoint_hash != transfer["checkpoint_sha256"]:
            raise ValueError("Evaluation changed or replaced the trained checkpoint")
        if re.search(r"Epoch time:|train_loss|val_loss", log.read_text()):
            raise ValueError("Unexpected training in evaluation stage")
        metrics = base.evaluation.evaluate(checkpoint.parent / "validation", folder / "gt_segmentations", cases, output)
        evidence.update(status="CT_APPEARANCE_EVALUATION_STAGE_PASS", validated_cases=cases,
                        checkpoint_sha256=checkpoint_hash, checkpoint_transfer_verified=True,
                        training_contract_sha256=args.training_contract_sha256,
                        initial_state_sha256=transfer["initial_state_sha256"],
                        case_metrics_sha256=sha(output / "case_metrics.csv"), native_exports_verified=True,
                        empty_predictions=sum(r["empty_prediction"] for r in metrics),
                        infinite_hd95_cases=sum(not math.isfinite(r["hd95_mm"]) for r in metrics))
        if args.mode == "PILOT":
            timing = json.loads((output / "validation_timing.json").read_text())
            evidence.update(validation_timing=timing, epoch_seconds=transfer["epoch_seconds"],
                            capacity=stage_capacity(transfer["epoch_seconds"], timing, workloads, selected, transfer["setup_seconds"], setup))
    evidence["observed_notebook_seconds"] = args.notebook_setup_seconds + time.monotonic() - started
    if args.mode == "FULL" and evidence["observed_notebook_seconds"] > SESSION_LIMIT:
        raise ValueError("Exceeded this stage's 10-hour acceptance limit")
    write_json(output / "experiment_contract.json", evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["TRAIN", "EVALUATE", "PILOT_CHAIN"], required=True)
    parser.add_argument("--mode", choices=["PILOT", "FULL"], required=True)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--notebook-setup-seconds", type=float, required=True)
    for name in ("approval", "review", "quota", "training-contract"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--training-contract-sha256")
    args = parser.parse_args()
    def interrupt(signum, frame):
        raise InterruptedError("Only this staged notebook's worker interrupted/timed out")
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGALRM, interrupt)
    signal.alarm(max(1, int((7200 if args.mode == "PILOT" else SESSION_LIMIT) - args.notebook_setup_seconds)))
    try:
        if args.stage == "PILOT_CHAIN":
            if args.mode != "PILOT":
                raise ValueError("Chained FULL execution is forbidden; use separate saved sessions")
            root = args.output_root
            args.stage, args.output_root = "TRAIN", root / "training"
            a = run_stage(args)
            args.stage, args.output_root, args.notebook_setup_seconds = "EVALUATE", root / "evaluation", 0.
            args.training_contract = root / "training/experiment_contract.json"
            args.training_contract_sha256 = sha(args.training_contract)
            b = run_stage(args)
            b.update(status="CT_APPEARANCE_STAGED_PILOT_PASS", stage="PILOT_CHAIN",
                     training_stage_contract_sha256=sha(args.training_contract),
                     evaluation_stage_contract_sha256=sha(root / "evaluation/experiment_contract.json"),
                     pilot_limitation="Separate worker/checkpoint reload, same Kaggle pilot session; not model performance")
            write_json(root / "experiment_contract.json", b)
            print(json.dumps(b, indent=2, allow_nan=False))
        else:
            print(json.dumps(run_stage(args), indent=2, allow_nan=False))
    except BaseException as error:
        if args.output_root.exists():
            write_json(args.output_root / "failure.json", dict(status="FAILED_NOT_ACCEPTED", error=str(error)))
        raise


if __name__ == "__main__":
    main()
