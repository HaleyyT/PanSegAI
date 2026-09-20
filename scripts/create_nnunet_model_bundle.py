#!/usr/bin/env python3
"""Create and self-validate a portable PanSegAI nnU-Net model_bundle.json.

Arrange the exported Kaggle artifacts under one bundle root before running this
tool. Paths embedded in the bundle are relative, so the resulting folder can be
uploaded back to Kaggle or copied to another machine without rewriting it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from importlib.metadata import version
from pathlib import Path

import nibabel as nib
import numpy as np

from pansegai.inference.model_bundle import (
    TARGET_MAPPING,
    TARGET_VERSION,
    load_and_validate_model_bundle,
    sha256_file,
)


def relative_artifact(path: Path, root: Path) -> dict[str, str]:
    resolved, base = path.resolve(), root.resolve()
    if not resolved.is_file() or not resolved.is_relative_to(base):
        raise ValueError(f"Bundle artifact must be a file inside {base}: {resolved}")
    return {"path": resolved.relative_to(base).as_posix(), "sha256": sha256_file(resolved)}


def validate_derived_labels(labels_dir: Path, split_manifest: Path) -> dict[str, object]:
    with split_manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = sorted(row["case_id"] for row in rows if row.get("role") == "development")
    observed = sorted(path.name.removesuffix(".nii.gz") for path in labels_dir.glob("*.nii.gz"))
    if observed != expected:
        raise ValueError(
            "Derived labels must contain exactly the 223 development cases; "
            f"missing={sorted(set(expected)-set(observed))[:10]}, "
            f"unexpected={sorted(set(observed)-set(expected))[:10]}"
        )
    label_hashes: dict[str, str] = {}
    for case_id in expected:
        path = labels_dir / f"{case_id}.nii.gz"
        image = nib.load(str(path))
        values = np.unique(np.asanyarray(image.dataobj))
        if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
            raise ValueError(f"Derived label is not binary parenchyma for {case_id}: {values.tolist()}")
        if 1 not in values:
            raise ValueError(f"Derived parenchyma label is empty for {case_id}")
        label_hashes[case_id] = sha256_file(path)
    return {
        "case_count": len(expected),
        "labels": [0, 1],
        "per_case_sha256": label_hashes,
    }


def validate_derived_images(images_dir: Path, split_manifest: Path) -> dict[str, object]:
    with split_manifest.open(newline="") as handle:
        expected = sorted(row["case_id"] for row in csv.DictReader(handle) if row.get("role") == "development")
    observed = sorted(path.name.removesuffix("_0000.nii.gz") for path in images_dir.glob("*_0000.nii.gz"))
    if observed != expected:
        raise ValueError(
            "Derived images must contain exactly the 223 development cases; "
            f"missing={sorted(set(expected)-set(observed))[:10]}, "
            f"unexpected={sorted(set(observed)-set(expected))[:10]}"
        )
    hashes: dict[str, str] = {}
    for case_id in expected:
        path = images_dir / f"{case_id}_0000.nii.gz"
        image = nib.load(str(path))
        if image.ndim != 3 or not np.isfinite(np.asanyarray(image.dataobj)).all():
            raise ValueError(f"Derived image is not a finite 3-D NIfTI for {case_id}")
        hashes[case_id] = sha256_file(path)
    return {"case_count": len(expected), "per_case_sha256": hashes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Must be model_bundle.json inside bundle-root.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--configuration", default="3d_fullres")
    parser.add_argument("--trainer", default="nnUNetTrainer")
    parser.add_argument("--plans-identifier", default="nnUNetPlans")
    parser.add_argument("--checkpoint-name", default="checkpoint_final.pth")
    parser.add_argument(
        "--folds",
        nargs="+",
        choices=["0", "1", "2"],
        default=["0", "1", "2"],
        help="Completed folds to package; use --folds 0 for the initial Tversky model.",
    )
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--splits-final", type=Path, required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--plans-json", type=Path, required=True)
    parser.add_argument("--derived-dataset-provenance", type=Path, required=True)
    parser.add_argument("--derived-labels-dir", type=Path, required=True)
    parser.add_argument("--derived-images-dir", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--environment", required=True, help="Short Kaggle image/runtime description.")
    args = parser.parse_args()

    root, output = args.bundle_root.resolve(), args.output.resolve()
    if output.parent != root or output.name != "model_bundle.json":
        raise ValueError("--output must be <bundle-root>/model_bundle.json")
    if not args.results_root.resolve().is_relative_to(root):
        raise ValueError("--results-root must be inside bundle-root")
    split_artifact = relative_artifact(args.split_manifest, root)
    label_validation = validate_derived_labels(args.derived_labels_dir, args.split_manifest)
    label_manifest = root / "derived_label_hashes.json"
    label_manifest.write_text(json.dumps(label_validation, indent=2) + "\n")
    image_validation = validate_derived_images(args.derived_images_dir, args.split_manifest)
    image_manifest = root / "derived_image_hashes.json"
    image_manifest.write_text(json.dumps(image_validation, indent=2) + "\n")

    training_folder = (
        args.results_root.resolve()
        / args.dataset_name
        / f"{args.trainer}__{args.plans_identifier}__{args.configuration}"
    )
    folds = {
        fold: relative_artifact(
            training_folder / f"fold_{fold}" / args.checkpoint_name, root
        )
        for fold in dict.fromkeys(args.folds)
    }
    payload = {
        "schema_version": 1,
        "run_id": args.run_id,
        "nnunet_version": version("nnunetv2"),
        "git_commit": args.git_commit,
        "environment": args.environment,
        "dataset_name": args.dataset_name,
        "configuration": args.configuration,
        "trainer": args.trainer,
        "plans_identifier": args.plans_identifier,
        "checkpoint_name": args.checkpoint_name,
        "results_root": args.results_root.resolve().relative_to(root).as_posix(),
        "target": {"version": TARGET_VERSION, "mapping": TARGET_MAPPING},
        "artifacts": {
            "split_manifest": split_artifact,
            "splits_final": relative_artifact(args.splits_final, root),
            "dataset_json": relative_artifact(args.dataset_json, root),
            "plans_json": relative_artifact(args.plans_json, root),
            "derived_dataset_provenance": relative_artifact(args.derived_dataset_provenance, root),
            "derived_image_hashes": relative_artifact(image_manifest, root),
            "derived_label_hashes": relative_artifact(label_manifest, root),
        },
        "folds": folds,
    }
    staged_output = root / ".model_bundle.tmp.json"
    staged_output.write_text(json.dumps(payload, indent=2) + "\n")
    try:
        validated = load_and_validate_model_bundle(staged_output)
    except Exception:
        staged_output.unlink(missing_ok=True)
        raise
    os.replace(staged_output, output)
    print(f"Validated model bundle: {output}")
    print(f"Run: {validated.run_id}")
    print(f"Evidence status: {validated.evidence_status} ({validated.manifest_status})")
    print(f"OOF validation counts: {validated.validation_fold_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
