"""Explicit human-approved compute-budget amendment, not new scientific evidence.

The three original E2 modules remain byte-for-byte unchanged. Version 3 still
FAILS its original 10-hour gate. This separate launcher admits the exact same
evidence under the human-approved 11-hour budget, with all other gates retained.
It changes parent-process admission/deadlines only; the trainer is unchanged.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
import signal

import ct_sampling_timing_runtime as runtime

VERSION = "ct_e2_human_budget_amendment_v1"
ORIGINAL_BUDGET = 36000
APPROVED_BUDGET = 39600
ORIGINAL_VALIDATE = runtime.validate_approval
PILOT_SOURCES = {
    "ct_sampling_timing_runtime.py": "334af84563a2dc519a9c7a8f4d70cf4bf8501cbc86fe56fe59dd4ab68cba77fb",
    "ct_sampling_runtime.py": "7c0d89c3da790d8993d152646f2eaf237a12f8a9400cc8cfc521e5bf8611a80a",
    "ct_resolution_runtime.py": "0eee748175eb24f863f016889e9894830dce5f1a77695c266f5be0ec97983dc3",
}


def quota_decision(remaining_gpu_hours, mri_running):
    """Conservative allocation allowance, NOT a claim about Kaggle billing.

    Reserve two GPU-hours per wall-hour of the full 11-hour cap, plus two hours
    of headroom. Preserve the separate 22-hour MRI reservation while it runs.
    Submission must use freshly observed account allowance and job status.
    """
    if not math.isfinite(remaining_gpu_hours) or remaining_gpu_hours < 0:
        raise ValueError("Missing finite remaining GPU allowance")
    ct_required = 2 * (APPROVED_BUDGET / 3600) + 2
    mri_reservation = 22 if mri_running else 0
    return dict(remaining_gpu_hours=remaining_gpu_hours,
                mri_reservation_gpu_hours=mri_reservation,
                ct_required_gpu_hours=ct_required,
                required_total_gpu_hours=ct_required + mri_reservation,
                resource_gate_pass=remaining_gpu_hours >= ct_required + mri_reservation)


def check_amendment(amendment, approval_path):
    """Bind the human decision to exact saved evidence and unchanged code."""
    expected = dict(version=VERSION, original_budget_seconds=ORIGINAL_BUDGET,
                    approved_budget_seconds=APPROVED_BUDGET, pilot_saved_version=3,
                    human_authorised=True, fold=2, arm="SAMPLING", seed=20261008,
                    scientific_sources_sha256=PILOT_SOURCES)
    if any(amendment.get(k) != v for k, v in expected.items()):
        raise ValueError("Missing/wrong explicit 11-hour budget authorisation")
    if runtime.integrity.file_hash(approval_path) != amendment["pilot_contract_sha256"]:
        raise ValueError("Original downloaded pilot contract changed")
    if runtime.integrity.file_hash(__file__) != amendment["budget_launcher_sha256"]:
        raise ValueError("Budget launcher differs from reviewed amendment")
    for name, digest in PILOT_SOURCES.items():
        if runtime.integrity.file_hash(Path(__file__).with_name(name)) != digest:
            raise ValueError("Scientific runtime changed since pilot: " + name)


def validate_amended_approval(evidence, binding, split, selected, workloads, seed, *, amendment):
    """Reuse ALL original checks, retaining the original failed timing result.

    Only the exact capacity-gate rejection may be reconsidered. A changed seed,
    code, GPU, input, split, repeated prediction or timing value still fails.
    Budget restoration is guaranteed even if validation raises an exception.
    """
    if (amendment.get("approved_budget_seconds") != APPROVED_BUDGET
            or amendment.get("original_budget_seconds") != ORIGINAL_BUDGET
            or amendment.get("human_authorised") is not True):
        raise ValueError("No explicit budget amendment")
    if (len(split.get("train", [])) != 149 or len(split.get("val", [])) != 74
            or len(set(split["train"])) != 149 or len(set(split["val"])) != 74
            or set(split["train"]) & set(split["val"])
            or set(workloads) != set(split["val"]) or len(selected) != 3):
        raise ValueError("Budget amendment cannot change the 149/74 held-out fold")
    previous_budget = runtime.TOTAL_BUDGET_SECONDS
    runtime.TOTAL_BUDGET_SECONDS = ORIGINAL_BUDGET
    try:
        projection = runtime.capacity_projection(evidence["epoch_seconds"], evidence["validation_timing"],
                                                workloads, selected, evidence["capacity"]["setup_seconds"])
        if projection != evidence["capacity"] or projection["full_runtime_gate_pass"]:
            raise ValueError("Not the unchanged failed original 10-hour projection")
        try:
            ORIGINAL_VALIDATE(evidence, binding, split, selected, workloads, seed)
        except ValueError as error:
            if str(error) != "Capacity evidence fails the 10h admission gate":
                raise
        else:
            raise ValueError("Original rejection unexpectedly disappeared")
    finally:
        runtime.TOTAL_BUDGET_SECONDS = previous_budget
    if projection["projected_total_seconds"] > APPROVED_BUDGET:
        raise ValueError("Recomputed projection exceeds the approved 11-hour budget")
    return dict(original_capacity=projection, approved_budget_seconds=APPROVED_BUDGET,
                amended_budget_gate_pass=True,
                remaining_projected_headroom_seconds=APPROVED_BUDGET - projection["projected_total_seconds"])


def run_full(args, amendment):
    """Fresh full training only. Quota/duplicate checks are submission prerequisites."""
    if args.mode != "FULL" or (args.fold, args.arm, args.seed) != (2, "SAMPLING", 20261008):
        raise ValueError("Amendment authorises only the unchanged fresh full fold-2 job")
    check_amendment(amendment, args.approval)
    runtime.TOTAL_BUDGET_SECONDS = APPROVED_BUDGET
    runtime.validate_approval = partial(validate_amended_approval, amendment=amendment)

    def stop_requested(signum, frame):
        raise KeyboardInterrupt("Stop requested; terminate the full-run process group")

    def budget_reached(signum, frame):
        raise TimeoutError("Authorised 11-hour total budget reached; not accepted")

    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGALRM, budget_reached)
    signal.setitimer(signal.ITIMER_REAL, max(1., APPROVED_BUDGET - args.notebook_setup_seconds))
    try:
        runtime.run(args)
        # Record the amendment separately AND in this new full-run contract.
        # Never rewrite the historical timing contract or its failed flag.
        output = args.output_root
        evidence = json.loads((output / "experiment_contract.json").read_text())
        if evidence["total_elapsed_seconds"] > APPROVED_BUDGET:
            raise ValueError("Full output exceeded the authorised 11-hour budget")
        evidence["user_budget_amendment"] = amendment
        evidence["full_total_budget_seconds"] = APPROVED_BUDGET
        runtime.integrity.write_json(output / "budget_amendment.json", amendment)
        runtime.integrity.write_json(output / "experiment_contract.json", evidence)
    except Exception as error:
        if getattr(args, "output_created", False):
            runtime.integrity.write_json(args.output_root / "failure.json", {
                "status": "FAILED_NOT_ACCEPTED", "approved_budget_seconds": APPROVED_BUDGET,
                "error": str(error).replace("10h", "11h (authorised budget amendment)")})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        runtime.validate_approval = ORIGINAL_VALIDATE
        runtime.TOTAL_BUDGET_SECONDS = ORIGINAL_BUDGET


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["FULL"], required=True)
    parser.add_argument("--fold", type=int, default=2)
    parser.add_argument("--arm", default="SAMPLING")
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--notebook-setup-seconds", type=float, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--budget-amendment", type=Path, required=True)
    args = parser.parse_args()
    run_full(args, json.loads(args.budget_amendment.read_text()))
