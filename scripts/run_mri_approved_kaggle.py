#!/usr/bin/env python3
"""Kaggle MRI preprocessing or one 100-epoch fold, with fail-closed inputs.

No input path or split is guessed. Exactly one approved protocol is required.
Do not turn an integrity error into a warning to make Save & Run All finish.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pansegai.data.mri_governed_workflow import (
    checked_path, file_hash, fold_splits, read_rows, seal, unique, verify_seal, write_json, write_rows,
)
from pansegai.data.mri_nnunet_preprocessing import (
    build_nnunet_derivative, load_frozen_manifest, load_geometry_policy, load_target_mapping,
)
from pansegai.data.mri_audit import content_digest


def run_command(command: list[str], output: Path, env: dict, timeout: int) -> None:
    """Write real subprocess output; stream the log instead of hiding progress."""
    import threading

    print("Running:", " ".join(command), flush=True)
    env = {**env, "PATH": str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")}
    # Each stage starts its own process group, so timeout kills its workers too.
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, start_new_session=True)
    def drain() -> None:
        with output.open("w") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        import signal
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise RuntimeError("Stage exceeded its runtime budget; outputs are incomplete, NOT successful")
    finally:
        reader.join(timeout=30)
    if process.returncode:
        raise RuntimeError(f"Stage failed with exit {process.returncode}; see {output}")


def protocol_context(input_root: Path) -> tuple[Path, dict, list[dict], dict]:
    # Saved preprocessing includes an evidence copy. It is not the separately
    # attached protocol authority, and must not create discovery ambiguity.
    candidates = [p for p in input_root.rglob("protocol.json") if p.parent.name != "frozen_protocol"]
    if len(candidates) != 1:
        raise ValueError(f"Attach exactly one standalone frozen protocol; found {len(candidates)}")
    protocol = candidates[0].parent
    verify_seal(protocol)
    policy = json.loads((protocol / "protocol.json").read_text())
    if policy["status"] != "FROZEN" or policy["dataset"] != "PanSegData T2 only":
        raise ValueError("Expected frozen PanSegData T2 protocol")
    if policy["epochs"] != 100 or policy["trainer"] != "nnUNetTrainer_100epochs":
        raise ValueError("This workflow requires the explicit 100-epoch trainer")
    if version("nnunetv2") != policy["nnunet_version"]:
        raise ValueError("Installed nnU-Net does not match the pinned protocol")
    target = load_target_mapping(protocol / "target_mapping.json", "FORMAL")
    geometry = load_geometry_policy(protocol / "geometry_policy.json", "FORMAL")
    dev = load_frozen_manifest(protocol / "manifest.csv", target["target_version"], geometry["geometry_policy_version"])
    if any(not r.get("canonical_centre") or r["canonical_centre"] == "UNKNOWN" for r in dev):
        raise ValueError("Development contains unresolved centre provenance")
    all_rows = read_rows(protocol / "manifest.csv")
    splits = fold_splits(all_rows)
    if splits != json.loads((protocol / "splits_final.json").read_text()):
        raise ValueError("Frozen splits do not match the manifest")
    return protocol, policy, dev, target


def source_matches(path: Path, fingerprint: dict, kind: str) -> None:
    """Accept repackaging only when decoded values AND affine are identical."""
    if file_hash(path) == fingerprint[f"{kind}_sha256"]:
        return
    import nibabel as nib
    import numpy as np
    volume = nib.load(str(path))
    if content_digest(np.asanyarray(volume.dataobj), volume.affine) != fingerprint[f"{kind}_content_sha256"]:
        raise ValueError(f"Source content/geometry mismatch: {fingerprint['case_id']} {kind}")


def resolve_portable_source(source: Path, dev: list[dict]) -> dict[str, Path]:
    """Allow gzip extraction, never content changes, extra cases or ambiguity.

    Source administrative files remain byte-checked. Medical files are checked
    against byte/canonical fingerprints by source_matches before the builder.
    Protocol/code packages still require their complete original byte seals.
    """
    index = json.loads((source / "integrity.json").read_text())
    medical = lambda name: name.endswith((".nii", ".nii.gz"))
    metadata = {name: digest for name, digest in index.items() if not medical(name)}
    actual_metadata = {str(p.relative_to(source)) for p in source.rglob("*")
                       if p.is_file() and p.name != "integrity.json" and not medical(p.name)}
    if actual_metadata != set(metadata):
        raise ValueError("Source metadata inventory mismatch")
    for name, digest in metadata.items():
        if file_hash(checked_path(source, name)) != digest:
            raise ValueError(f"Source metadata hash mismatch: {name}")
    resolved = {}
    for row in dev:
        for field in ("source_image_path", "source_mask_path"):
            relative = row[field]
            variants = {relative, relative[:-3] if relative.endswith(".gz") else relative + ".gz"}
            matches = [checked_path(source, name) for name in variants if checked_path(source, name).is_file()]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous source NIfTI: {relative}")
            resolved[relative] = matches[0]
    actual = {p.resolve() for p in source.rglob("*") if p.is_file() and medical(p.name)}
    if actual != set(resolved.values()):
        raise ValueError("Unexpected, missing or locked NIfTI in development source")
    return resolved


def verify_preprocessed_arrays(folder: Path, dataset: Path, cases: set[str], config: dict, output: Path) -> None:
    """Check actual transformed arrays and record physical foreground changes.

    -1 is nnU-Net's outside-image ignore value, not a new anatomical label.
    Resampling changes voxel counts; physical volume changes are review flags,
    not an arbitrary automatic exclusion threshold.
    """
    import blosc2
    import nibabel as nib
    import numpy as np

    stats = []
    views = output / "preprocessing_qc_views"
    views.mkdir()
    for index, case in enumerate(sorted(cases)):
        if (folder / f"{case}.b2nd").exists():
            data = blosc2.open(str(folder / f"{case}.b2nd"), mode="r")[:]
            seg = blosc2.open(str(folder / f"{case}_seg.b2nd"), mode="r")[:]
        else:
            with np.load(folder / f"{case}.npz") as arrays:
                data, seg = arrays["data"], arrays["seg"]
        if data.shape != seg.shape or data.shape[0] != 1 or not np.isfinite(data).all():
            raise ValueError(f"Invalid preprocessed image/mask arrays: {case}")
        if not set(np.unique(seg)).issubset({-1, 0, 1}) or not (seg == 1).any():
            raise ValueError(f"Invalid labels or lost foreground after resampling: {case}")
        raw = nib.load(str(dataset / "labelsTr" / f"{case}.nii.gz"))
        before = int((np.asanyarray(raw.dataobj) == 1).sum()) * abs(np.linalg.det(raw.affine[:3, :3])) / 1000
        after = int((seg == 1).sum()) * float(np.prod(config["spacing"])) / 1000
        stats.append({"case_id": case, "source_foreground_ml": before,
                      "resampled_foreground_ml": after, "relative_volume_change": (after - before) / before,
                      "resampled_shape": json.dumps(list(data.shape)), "finite_intensities": True,
                      "review_note": "Inspect volume changes; no annotations altered to force agreement"})
        # One source-representative case per prefix plus specifically flagged
        # cases. The label selects a QC display slice only, never an input crop.
        chosen = index == 0 or case.split("_")[0] != sorted(cases)[index - 1].split("_")[0]
        if chosen or case in {"NWU_0017", "NYU_0054", "NYU_0080", "NYU_0085", "MCF_0114"}:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            z = int(np.median(np.where(seg[0] == 1)[0]))
            figure, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(data[0, z], cmap="gray")
            overlay = np.ma.masked_where(seg[0, z] != 1, seg[0, z])
            ax.imshow(overlay, cmap="Purples", vmin=0, vmax=1, alpha=0.4)
            ax.set_title(f"{case}: resampled reference (NOT prediction), axis-0 slice {z}")
            ax.axis("off")
            figure.savefig(views / f"{case}.png", bbox_inches="tight")
            plt.close(figure)
        if (index + 1) % 25 == 0 or index + 1 == len(cases):
            print(f"Verified transformed arrays: {index + 1}/{len(cases)}", flush=True)
    write_rows(output / "preprocessing_volume_checks.csv", stats)


def preprocess(input_root: Path, output: Path, protocol: Path, policy: dict, dev: list[dict], target: dict) -> None:
    import nibabel as nib
    import numpy as np

    source = unique(input_root, "mri_source_scope.json").parent
    portable_paths = resolve_portable_source(source, dev)
    fingerprints = unique(input_root, "source_fingerprints.csv").parent
    verify_seal(fingerprints)
    scope = json.loads((source / "mri_source_scope.json").read_text())
    expected = {r["source_case_id"] for r in dev}
    if scope["status"] != "FROZEN_DEVELOPMENT_ONLY" or set(scope["case_ids"]) != expected:
        raise ValueError("Source must contain exactly the frozen development cohort")
    if scope["protocol_manifest_sha256"] != file_hash(protocol / "manifest.csv"):
        raise ValueError("Development source belongs to a different frozen manifest")
    lookup = {r["case_id"]: r for r in read_rows(fingerprints / "source_fingerprints.csv")}
    runtime_rows = []
    for index, row in enumerate(dev, 1):
        fingerprint = lookup[row["source_case_id"]]
        resolved = dict(row)
        for kind, field in (("image", "source_image_path"), ("mask", "source_mask_path")):
            if row[field] != fingerprint[f"{kind}_archive_member"]:
                raise ValueError("Fingerprint path does not match frozen source identity")
            path = portable_paths[row[field]]
            source_matches(path, fingerprint, kind)
            resolved[field] = str(path)
            resolved[f"source_{kind}_sha256"] = file_hash(path)
        runtime_rows.append(resolved)
        if index % 25 == 0 or index == len(dev):
            print(f"Verified development pairs: {index}/{len(dev)}", flush=True)
    raw_root = output / "nnUNet_raw"
    geometry = load_geometry_policy(protocol / "geometry_policy.json", "FORMAL")
    result = build_nnunet_derivative(runtime_rows, target, raw_root, policy["dataset_id"], "FORMAL", geometry_policy=geometry)
    dataset = Path(result["dataset_dir"])
    env = dict(os.environ, nnUNet_raw=str(raw_root), nnUNet_preprocessed=str(output / "nnUNet_preprocessed"),
               nnUNet_results=str(output / "nnUNet_results"), OMP_NUM_THREADS="2", MPLBACKEND="Agg")
    workers = str(policy["preprocessing_workers"])
    run_command(["nnUNetv2_plan_and_preprocess", "-d", str(policy["dataset_id"]), "--verify_dataset_integrity",
                 "-c", policy["configuration"], "-np", workers, "-npfp", workers],
                output / "preprocessing.log", env, policy["preprocessing_timeout_seconds"])
    preprocessed = output / "nnUNet_preprocessed" / dataset.name
    plan = json.loads((preprocessed / "nnUNetPlans.json").read_text())
    config = plan["configurations"][policy["configuration"]]
    if config["normalization_schemes"] != ["ZScoreNormalization"]:
        raise ValueError("Unexpected MRI normalisation plan; review before training")
    configuration_data = preprocessed / config["data_identifier"]
    # nnU-Net versions may use npz or blosc2 files. Require data AND properties
    # for every development case; reject extras rather than assuming completion.
    properties = {p.stem for p in configuration_data.glob("*.pkl")}
    if properties != expected:
        raise ValueError("Preprocessed properties do not match frozen development membership")
    for case in expected:
        if not any((configuration_data / f"{case}{suffix}").exists() for suffix in (".npz", ".b2nd")):
            raise ValueError(f"Missing preprocessed image data: {case}")
    gt = preprocessed / "gt_segmentations"
    if {p.name.removesuffix(".nii.gz") for p in gt.glob("*.nii.gz")} != expected:
        raise ValueError("Preprocessed ground-truth membership mismatch")
    for path in gt.glob("*.nii.gz"):
        mask = np.asanyarray(nib.load(str(path)).dataobj)
        if set(np.unique(mask)) != {0, 1}:
            raise ValueError(f"Invalid or disappeared source foreground: {path.name}")
    verify_preprocessed_arrays(configuration_data, dataset, expected, config, output)
    splits = json.loads((protocol / "splits_final.json").read_text())
    write_json(preprocessed / "splits_final.json", splits)
    shutil.copytree(protocol, output / "frozen_protocol")
    write_json(output / "plan_review.json", {"spacing": config["spacing"], "patch_size": config["patch_size"],
               "normalization_schemes": config["normalization_schemes"],
               "resampling_fn_data": config.get("resampling_fn_data"), "resampling_fn_seg": config.get("resampling_fn_seg"),
               "note": "Inspect this plan and before/after views before launching training; spacing not manually forced."})
    write_json(output / "mri_preprocessing_contract.json", {
        "status": "PREPROCESSING_COMPLETE", "protocol_manifest_sha256": file_hash(protocol / "manifest.csv"),
        "dataset_name": dataset.name, "case_ids": sorted(expected), "nnunet_version": policy["nnunet_version"],
        "splits": splits, "source_verified": True, "planning_scope": "SHARED_DEVELOPMENT_ONLY",
        "annotation_review": "SCREENING_BASED_ELIGIBILITY_ADOPTION_NOT_CLINICAL_ADJUDICATION",
        "workflow_runtime_sha256": file_hash(Path(__file__))})
    seal(output, "artifact_integrity.json")


def train(input_root: Path, output: Path, protocol: Path, policy: dict, dev: list[dict], fold: int) -> None:
    import torch
    if not torch.cuda.is_available():
        raise ValueError("Enable Kaggle CUDA GPU for training")
    contract_path = unique(input_root, "mri_preprocessing_contract.json")
    artifact = contract_path.parent
    verify_seal(artifact, "artifact_integrity.json")
    contract = json.loads(contract_path.read_text())
    if (contract["status"] != "PREPROCESSING_COMPLETE"
            or contract["protocol_manifest_sha256"] != file_hash(protocol / "manifest.csv")
            or contract["case_ids"] != sorted(r["source_case_id"] for r in dev)
            or contract["nnunet_version"] != policy["nnunet_version"]):
        raise ValueError("Preprocessing artifact/protocol contract mismatch")
    splits = json.loads((protocol / "splits_final.json").read_text())
    dataset = contract["dataset_name"]
    if contract["splits"] != splits or json.loads((artifact / "nnUNet_preprocessed" / dataset / "splits_final.json").read_text()) != splits:
        raise ValueError("Training fold assignments changed")
    # Preprocessed datasets need a writable directory (nnU-Net may unpack data).
    # Raw source stays read-only on the attached saved preprocessing artifact.
    shutil.copytree(artifact / "nnUNet_preprocessed", output / "nnUNet_preprocessed")
    env = dict(os.environ, nnUNet_raw=str(artifact / "nnUNet_raw"),
               nnUNet_preprocessed=str(output / "nnUNet_preprocessed"), nnUNet_results=str(output / "nnUNet_results"),
               OMP_NUM_THREADS="2", nnUNet_n_proc_DA="2", MPLBACKEND="Agg")
    run_command(["nnUNetv2_train", str(policy["dataset_id"]), policy["configuration"], str(fold),
                 "-tr", policy["trainer"], "--npz", "-device", "cuda"],
                output / f"training_fold_{fold}.log", env, policy["training_timeout_seconds"])
    checkpoint = unique(output / "nnUNet_results", "checkpoint_final.pth") if list((output / "nnUNet_results").rglob("checkpoint_final.pth")) else unique(output / "nnUNet_results", "checkpoint_final.pt")
    validation = checkpoint.parent / "validation"
    predicted = {p.name.removesuffix(".nii.gz") for p in validation.glob("*.nii.gz")}
    if predicted != set(splits[fold]["val"]):
        raise ValueError("Final validation prediction membership differs from held-out fold")
    write_json(output / "mri_training_contract.json", {"status": "FOLD_TRAINING_AND_VALIDATION_COMPLETE",
               "fold": fold, "epochs": 100, "trainer": policy["trainer"], "split": splits[fold],
               "target_version": dev[0]["target_version"], "protocol_manifest_sha256": file_hash(protocol / "manifest.csv"),
               "checkpoint_sha256": file_hash(checkpoint), "checkpoint": str(checkpoint.relative_to(output)),
               "workflow_runtime_sha256": file_hash(Path(__file__))})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["preprocess", "train"])
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2])
    args = parser.parse_args()
    if args.output_root.exists():
        raise ValueError("Choose a fresh output directory; never overwrite previous evidence")
    if args.stage == "train" and args.fold is None:
        raise ValueError("Training requires --fold 0, 1 or 2")
    protocol, policy, dev, target = protocol_context(args.input_root)
    args.output_root.mkdir(parents=True)
    try:
        if args.stage == "preprocess":
            preprocess(args.input_root, args.output_root, protocol, policy, dev, target)
        else:
            train(args.input_root, args.output_root, protocol, policy, dev, args.fold)
    except Exception as error:
        write_json(args.output_root / "workflow_failure.json", {"status": "FAILED_NOT_COMPLETE", "message": str(error)})
        raise
    print(f"COMPLETE: {args.stage}; output: {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
