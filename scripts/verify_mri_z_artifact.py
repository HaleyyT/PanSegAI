"""Independent local review of an EXACT downloaded MRI saved-run output.

Run only after downloading the requested version, not whatever output is latest.
This writes a new review directory, never edits original run contracts/exports.
It verifies execution/capacity, not model improvement or clinical acceptance.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pickle
import sys

import blosc2
import numpy as np
import torch
import mri_z_acquisition as acquisition
import mri_z_runtime as runtime


def verify(root, preprocessed, frozen_protocol, original_integrity, output):
    if output.exists():
        raise ValueError("Use a fresh independent-review directory")
    evidence = json.loads((root / "experiment_contract.json").read_text())
    mode, arm = evidence["mode"], evidence["arm"]
    if (mode not in ("SMOKE", "FULL") or arm not in ("CONTROL", "Z_ACQUISITION")
            or evidence["status"] != ("MRI_Z_SMOKE_EXECUTION_PASS" if mode == "SMOKE" else "MRI_Z_FULL_EXECUTION_PASS")
            or evidence["fold"] != 2 or evidence["seed"] != 20261008
            or evidence["epochs"] != (5 if mode == "SMOKE" else 100)
            or evidence["locked_cases_used"] != 0):
        raise ValueError("Wrong or incomplete MRI saved-run identity")
    if runtime.file_hash(frozen_protocol / "manifest.csv") != runtime.MANIFEST_HASH:
        raise ValueError("Independent frozen manifest checksum mismatch")
    split = json.loads((frozen_protocol / "splits_final.json").read_text())[2]
    if evidence["split"] != split or len(split["train"]) != 200 or len(split["val"]) != 100:
        raise ValueError("Saved-run split differs from independently frozen 200/100 fold")
    expected_hashes = {"runtime_sha256": runtime.file_hash(runtime.__file__),
                       "operator_sha256": runtime.file_hash(acquisition.__file__),
                       "analysis_sha256": runtime.file_hash(Path(__file__).with_name("mri_z_analysis.py")),
                       "manifest_sha256": runtime.MANIFEST_HASH,
                       "preprocessing_sha256": runtime.PREPROCESS_HASH,
                       "plan_sha256": runtime.PLAN_HASH}
    binding = evidence["binding"]
    if any(binding.get(k) != value for k, value in expected_hashes.items()):
        raise ValueError("Run code/input hashes differ from the reviewed MRI implementation")
    if (binding["gpu"] != "Tesla T4" or binding["versions"]["torch"].split("+")[0] != "2.10.0"
            or binding["versions"]["nnunetv2"] != "2.8.1" or binding["versions"]["batchgeneratorsv2"] != "0.3.5"
            or binding["inference"] != {"mirroring": True, "tile_step_size": .5, "gaussian": True, "probabilities": True}):
        raise ValueError("Unreviewed GPU/software/inference recipe")
    index = json.loads(original_integrity.read_text())
    authoritative_plan = original_integrity.parent / "nnUNet_preprocessed" / preprocessed.name / "nnUNetPlans.json"
    if runtime.file_hash(authoritative_plan) != runtime.PLAN_HASH:
        raise ValueError("Independent authoritative plan checksum mismatch")
    planned_spacing = json.loads(authoritative_plan.read_text())["configurations"]["3d_fullres"]["spacing"]
    # The authoritative Kaggle plan may differ in serialisation from an older
    # local copy. Use its sealed hash and its copied policy spacing, but verify
    # every local training property against the ORIGINAL remote artifact index.
    arrays = preprocessed / "nnUNetPlans_3d_fullres"
    spacings = {}
    for case in split["train"]:
        props = arrays / f"{case}.pkl"
        member = f"nnUNet_preprocessed/{preprocessed.name}/nnUNetPlans_3d_fullres/{case}.pkl"
        if runtime.file_hash(props) != index[member]:
            raise ValueError("Independent training property fingerprint mismatch: " + case)
        with props.open("rb") as handle:
            spacings[case] = acquisition.native_spacing(pickle.load(handle), [0, 1, 2]).tolist()
    policy = acquisition.derive_policy(spacings, split["train"], planned_spacing)
    if policy != binding["policy"]:
        raise ValueError("Augmentation policy does not match independent training-only metadata")
    workloads = {}
    from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape
    for case in split["val"]:
        props = arrays / f"{case}.pkl"
        member = f"nnUNet_preprocessed/{preprocessed.name}/nnUNetPlans_3d_fullres/{case}.pkl"
        if runtime.file_hash(props) != index[member]:
            raise ValueError("Independent validation geometry metadata fingerprint mismatch: " + case)
        with props.open("rb") as handle:
            properties = pickle.load(handle)
        # Reconstruct all 100 shapes with the exact pinned preprocessing rule
        # from fingerprint-bound original crop/spacing metadata. Do NOT trust
        # a byte-mismatched local encoded array as the original Kaggle input.
        shape = compute_new_shape(properties["shape_after_cropping_and_before_resampling"],
                                  properties["spacing"], planned_spacing)
        workloads[case] = runtime.workload(shape, [40, 192, 224])
    selected = runtime.select_cases(workloads, split["val"])
    authoritative_folder = authoritative_plan.parent
    for case in selected:
        image = authoritative_folder / "nnUNetPlans_3d_fullres" / f"{case}.b2nd"
        member = f"nnUNet_preprocessed/{preprocessed.name}/nnUNetPlans_3d_fullres/{case}.b2nd"
        if runtime.file_hash(image) != index[member]:
            raise ValueError("Downloaded authoritative timing-array fingerprint mismatch: " + case)
        if runtime.workload(blosc2.open(str(image), mode="r").shape[1:], [40, 192, 224]) != workloads[case]:
            raise ValueError("Original array workload differs from independently reconstructed geometry")
    if mode == "SMOKE":
        capacity = runtime.validate_approval(evidence, binding, split, selected, workloads, arm, 20261008)
    else:
        capacity = None
        if evidence["validated_cases"] != split["val"] or evidence["observed_notebook_seconds"] > runtime.BUDGET:
            raise ValueError("Incomplete/over-budget full development evaluation")
    checkpoints = list(root.rglob("checkpoint_final.pth"))
    if len(checkpoints) != 1 or runtime.file_hash(checkpoints[0]) != evidence["checkpoint_sha256"]:
        raise ValueError("Missing/ambiguous/changed final checkpoint")
    checkpoint = checkpoints[0]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)  # Exact own hash-bound run, not arbitrary upload.
    if saved["current_epoch"] != evidence["epochs"] or saved["trainer_name"] != runtime.TRAINER:
        raise ValueError("Checkpoint metadata differs from this saved run")
    if any(not torch.isfinite(v).all() for v in saved["network_weights"].values() if torch.is_floating_point(v)):
        raise ValueError("Checkpoint contains non-finite model weights")
    del saved
    validation = checkpoint.parent / "validation"
    if runtime.file_hash(validation / "summary.json") != evidence["summary_sha256"]:
        raise ValueError("Validation summary changed")
    output.mkdir(parents=True)
    cases = selected if mode == "SMOKE" else split["val"]
    for case in cases:
        member = f"nnUNet_preprocessed/{preprocessed.name}/gt_segmentations/{case}.nii.gz"
        if runtime.file_hash(authoritative_folder / "gt_segmentations" / f"{case}.nii.gz") != index[member]:
            raise ValueError("Independent reference fingerprint mismatch: " + case)
    measurements = runtime.inspect_exports(validation, authoritative_folder, cases, output)
    if mode == "SMOKE":
        for case in cases:
            cold = json.loads((checkpoint.parent / "timing_validation" / case / "cold/validation/summary.json").read_text())
            warm = json.loads((checkpoint.parent / "timing_validation" / case / "warm/validation/summary.json").read_text())
            a, b = [v["metric_per_case"][0]["metrics"]["1"] for v in (cold, warm)]
            if any(a[k] != b[k] for k in ("TP", "FP", "FN", "Dice")):
                raise ValueError("Downloaded repeated inference does not agree")
    audit = [json.loads(line) for p in (root / "augmentation_audit").glob("*.jsonl") for line in p.read_text().splitlines()]
    if not audit or any(r["case_id"] not in split["train"] for r in audit):
        raise ValueError("Independent augmentation audit is empty or includes non-training cases")
    if arm == "Z_ACQUISITION" and not any(r["actually_applied"] for r in audit):
        raise ValueError("No evidence the candidate operator executed")
    if arm == "CONTROL" and any(r["actually_applied"] for r in audit):
        raise ValueError("CONTROL unexpectedly applied the Z acquisition operator")
    for row in audit:
        if row["actually_applied"]:
            params = row["parameters"]
            if (not params["base_mm"] <= params["target_mm"] <= min(1.5*params["base_mm"], policy["cap_mm"])
                    or params["sigma_voxels"] > .75 or row["segmentation_operator"] != "IDENTITY"):
                raise ValueError("Observed operator exceeds the registered bounds")
    report = {"status": "INDEPENDENT_MRI_Z_EXECUTION_REVIEW_PASS", "mode": mode, "arm": arm,
              "capacity": capacity, "validated_cases": cases, "audited_decisions": len(audit),
              "mean_dice": float(np.mean([r["dice"] for r in measurements])),
              "improvement_proven": False, "full_launch_requires_fresh_quota_and_duplicate_check": True,
              "geometry_verification": "All 100 workloads reconstructed using hash-matched original properties and pinned preprocessing shape rule; selected three arrays and references downloaded from original Kaggle artifact and byte-verified",
              "verification_script_sha256": runtime.file_hash(__file__)}
    runtime.write_json(output / "independent_verification.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--preprocessed", type=Path, required=True)
    parser.add_argument("--frozen-protocol", type=Path, required=True)
    parser.add_argument("--original-artifact-integrity", type=Path, required=True)
    parser.add_argument("--review-output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_root, args.preprocessed, args.frozen_protocol,
                            args.original_artifact_integrity, args.review_output), indent=2))
