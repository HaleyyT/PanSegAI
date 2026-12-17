#!/usr/bin/env python3
"""Frozen development MRI comparator. No training, split creation or label repair."""
from __future__ import annotations
import argparse
import html
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_mri_approved_kaggle import protocol_context, resolve_portable_source, source_matches, run_command
from pansegai.data.mri_governed_workflow import file_hash, read_rows, unique, verify_seal, write_rows
from pansegai.data.mri_nnunet_preprocessing import inspect_source_pair, load_geometry_policy
from pansegai.evaluation.mri_totalseg_metrics import binary_metrics
import nibabel as nib
import numpy as np


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def preflight(input_root, output):
    protocol, policy, dev, target = protocol_context(input_root)
    if target["normalized_mapping"] != {0: 0, 1: 1}:
        raise ValueError("This MRI comparator requires the approved binary source pancreas target")
    source = unique(input_root, "mri_source_scope.json").parent
    paths = resolve_portable_source(source, dev)
    scope = json.loads((source / "mri_source_scope.json").read_text())
    expected = {r["source_case_id"] for r in dev}
    if scope["status"] != "FROZEN_DEVELOPMENT_ONLY" or set(scope["case_ids"]) != expected or scope["protocol_manifest_sha256"] != file_hash(protocol / "manifest.csv"):
        raise ValueError("Source scope does not match the frozen development manifest")
    fingerprints = unique(input_root, "source_fingerprints.csv").parent
    verify_seal(fingerprints)
    lookup = {r["case_id"]: r for r in read_rows(fingerprints / "source_fingerprints.csv")}
    geometry = load_geometry_policy(protocol / "geometry_policy.json", "FORMAL")
    runtime = []
    for index, row in enumerate(dev, 1):
        resolved = dict(row)
        fingerprint = lookup[row["source_case_id"]]
        for kind, field in (("image", "source_image_path"), ("mask", "source_mask_path")):
            if row[field] != fingerprint[f"{kind}_archive_member"]:
                raise ValueError("Fingerprint and manifest source paths disagree")
            path = paths[row[field]]
            source_matches(path, fingerprint, kind)
            resolved[field] = str(path)
            resolved[f"source_{kind}_sha256"] = file_hash(path)
        inspect_source_pair(resolved, None, target["normalized_mapping"], geometry, "FORMAL")
        runtime.append(resolved)
        if index % 25 == 0 or index == len(dev):
            print(f"Verified source and approved geometry: {index}/{len(dev)}", flush=True)
    write_rows(output / "verified_source_inventory.csv", runtime)
    save_json(output / "input_contract.json", {
        "protocol_manifest_sha256": file_hash(protocol / "manifest.csv"),
        "fingerprint_table_sha256": file_hash(fingerprints / "source_fingerprints.csv"),
        "target_version": target["target_version"], "development_cases": len(dev),
        "policy": policy, "task": "total_mr", "roi_subset": None,
        "evaluated_roi": "pancreas", "crop_policy": "FULL_SCAN_NO_COARSE_ROI_CROP",
        "scope": "DEVELOPMENT_ONLY", "no_training": True,
    })
    return runtime


def overlay(image, prediction, reference, destination, case):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    data = np.asanyarray(image.dataobj)
    extent = np.where(np.any(prediction | reference, axis=(0, 1)))[0]
    slices = np.unique(np.quantile(extent, [0.2, 0.5, 0.8]).astype(int)) if len(extent) else [data.shape[2] // 2]
    low, high = np.percentile(data[np.isfinite(data)], [1, 99])
    fig, axes = plt.subplots(1, len(slices), figsize=(5 * len(slices), 5), squeeze=False)
    for ax, z in zip(axes[0], slices):
        ax.imshow(data[:, :, z].T, cmap="gray", origin="lower", vmin=low, vmax=high)
        ax.imshow(np.ma.masked_where(~prediction[:, :, z].T, prediction[:, :, z].T), cmap=ListedColormap(["#8b5cf6"]), alpha=0.42, origin="lower")
        if reference[:, :, z].any() and not reference[:, :, z].all():
            ax.contour(reference[:, :, z].T, levels=[0.5], colors=["#14b8a6"], linewidths=1)
        ax.set_title(f"{case} / voxel slice {z}"); ax.axis("off")
    fig.suptitle("Prediction: purple fill | Reference: teal outline | native voxel axes (not reoriented)")
    fig.savefig(destination, bbox_inches="tight", dpi=100); plt.close(fig)


def summary(rows):
    valid = [r for r in rows if r["technical_status"] == "SUCCESS"]
    result = {"attempted": len(rows), "successful": len(valid), "technical_failures": len(rows) - len(valid),
              "empty_predictions": sum(r.get("segmentation_state") == "EMPTY_PREDICTION" for r in valid)}
    for metric in ("dice", "iou", "hd95_mm", "false_positive_ml", "false_negative_ml"):
        values = [r[metric] for r in valid if r.get(metric) is not None]
        result[metric] = {"n": len(values), "undefined": len(valid) - len(values),
                          "mean": float(np.mean(values)) if values else None,
                          "median": float(np.median(values)) if values else None}
    return result


def run(config):
    output = Path(config["output_root"])
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite an earlier run.
    started = time.monotonic()
    rows = []
    try:
        save_json(output / "status.json", {"status": "VERIFYING_INPUTS"})
        dev = preflight(Path(config["input_root"]), output)
        if config.get("preflight_only"):
            save_json(output / "status.json", {"status": "PREFLIGHT_COMPLETE", "verified": len(dev), "inference_started": False})
            return
        if config["run_scope"] not in {"SMOKE", "FROZEN_DEVELOPMENT"}:
            raise ValueError("Unknown run scope")
        selected = dev if config["run_scope"] == "FROZEN_DEVELOPMENT" else dev[:int(config["smoke_case_count"])]
        if config["run_scope"] == "SMOKE" and not 1 <= int(config["smoke_case_count"]) <= len(dev):
            raise ValueError("Smoke case count must be between one and development cohort size")
        if not selected:
            raise ValueError("No cases selected")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Enable Kaggle GPU; refusing a silent CPU fallback")
        if version("TotalSegmentator") != "2.18.0":
            raise RuntimeError("Expected TotalSegmentator 2.18.0")
        env = dict(os.environ, TOTALSEG_HOME_DIR="/tmp/pansegai_mri_totalseg", OMP_NUM_THREADS="2")
        os.environ["TOTALSEG_HOME_DIR"] = env["TOTALSEG_HOME_DIR"]
        from totalsegmentator.config import setup_totalseg, set_config_key, get_weights_dir
        setup_totalseg(); set_config_key("send_usage_stats", False)
        save_json(output / "runtime.json", {"torch": torch.__version__, "cuda": torch.version.cuda,
                  "gpu": torch.cuda.get_device_name(0), "totalsegmentator": version("TotalSegmentator"),
                  "nnunetv2": version("nnunetv2"), "python": sys.version, "fast": False})
        for index, row in enumerate(selected, 1):
            remaining = int(config["total_budget_seconds"] - (time.monotonic() - started))
            if remaining < 60:
                raise RuntimeError("Runtime budget exhausted; partial results are NOT a complete baseline")
            case = row["source_case_id"]
            folder = output / "cases" / case; folder.mkdir(parents=True)
            result = {"case_id": case, "cv_fold": row["cv_fold"], "centre": row["canonical_centre"],
                      "screening_flags": row["screening_flags"], "geometry_review_status": row["geometry_review_status"]}
            tick = time.monotonic()
            print(f"Inference {index}/{len(selected)}: {case}", flush=True)
            save_json(output / "status.json", {"status": "RUNNING", "case_id": case, "completed": len(rows), "expected": len(selected)})
            try:
                command = ["TotalSegmentator", "-i", row["source_image_path"], "-o", str(folder),
                           "--task", "total_mr", "--device", "gpu",
                           "--nr_thr_resamp", "2", "--nr_thr_saving", "1"]
                run_command(command, folder / "inference.log", env, min(remaining, int(config["per_case_timeout_seconds"])))
                image = nib.load(row["source_image_path"]); ref = nib.load(row["source_mask_path"])
                mask = folder / "pancreas.nii.gz"; pred = nib.load(str(mask))
                if pred.shape != image.shape or not np.allclose(pred.affine, image.affine, rtol=0, atol=1e-5):
                    raise ValueError("Prediction is not on the original image grid; no silent repair")
                p, r = np.asanyarray(pred.dataobj), np.asanyarray(ref.dataobj)
                result.update(binary_metrics(p, r, pred.affine, ref.affine))
                overlay(image, p.astype(bool), r.astype(bool), folder / "overlay.png", case)
                for kind in ("image", "mask"):
                    if file_hash(Path(row[f"source_{kind}_path"])) != row[f"source_{kind}_sha256"]:
                        raise ValueError("Source changed during inference")
                result.update(technical_status="SUCCESS", prediction_sha256=file_hash(mask))
            except Exception as exc:
                result.update(technical_status="FAILED", error=f"{type(exc).__name__}: {exc}")
            result["elapsed_seconds"] = time.monotonic() - tick
            rows.append(result); save_json(folder / "result.json", result)
            fields = sorted({key for item in rows for key in item})
            write_rows(output / "per_case_results.csv", [{key: item.get(key) for key in fields} for item in rows])
            save_json(output / "summary.json", summary(rows))
        # Record the actual downloaded pretrained assets, rather than pretending
        # that the package version alone identifies model weights.
        save_json(output / "pretrained_asset_hashes.json", {str(p.relative_to(get_weights_dir())): file_hash(p)
                  for p in get_weights_dir().rglob("*") if p.is_file() and p.suffix in {".pth", ".json"}})
        for group in ("centre", "cv_fold"):
            save_json(output / f"{group}_summary.json", {value: summary([r for r in rows if r[group] == value]) for value in sorted({r[group] for r in rows})})
        cards = []
        for item in rows:
            case = html.escape(item["case_id"])
            cards.append(f'<h2>{case}</h2><pre>{html.escape(json.dumps(item, indent=2))}</pre>' +
                         (f'<img style="max-width:100%" src="cases/{case}/overlay.png">' if item["technical_status"] == "SUCCESS" else ""))
        (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>MRI development baseline</title><h1>TotalSegmentator MRI — development only</h1>' + "".join(cards))
        complete = len(rows) == len(selected) and all(r["technical_status"] == "SUCCESS" for r in rows)
        save_json(output / "status.json", {"status": ("SMOKE_COMPLETE" if config["run_scope"] == "SMOKE" else "DEVELOPMENT_COMPLETE") if complete else "INCOMPLETE",
                  "expected": len(selected), "elapsed_seconds": time.monotonic() - started, **summary(rows)})
        if config["run_scope"] == "SMOKE":
            save_json(output / "runtime_pilot.json", {
                "smoke_cases": len(rows), "development_cases": len(dev),
                "rough_projected_inference_seconds": sum(r["elapsed_seconds"] for r in rows) / len(rows) * len(dev),
                "limitation": "First case includes weight downloads; case sizes vary. This is NOT a guaranteed full-run ETA. Test several centres if near budget.",
            })
        if not complete:
            raise RuntimeError("One or more technical failures: inspect per_case_results.csv")
    except Exception as exc:
        save_json(output / "status.json", {"status": "INCOMPLETE", "error": str(exc), "elapsed_seconds": time.monotonic() - started, **summary(rows)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True)
    run(json.loads(Path(parser.parse_args().config).read_text()))
