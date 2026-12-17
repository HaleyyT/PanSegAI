#!/usr/bin/env python3
"""Render deterministic PanSegData T2 QC overlays and duplicate comparisons.

This tool is read-only with respect to the source ZIP.  It renders only cases
listed in the pre-specified human-QC ledger produced by ``audit_pansegdata_t2``.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from pansegai.data.mri_audit import pair_archive_members


def materialise(archive: zipfile.ZipFile, member: str, path: Path) -> None:
    with archive.open(member) as source, path.open("wb") as target:
        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)


def display_limits(image: np.ndarray) -> tuple[float, float]:
    finite = image[np.isfinite(image)]
    nonzero = finite[finite != 0]
    values = nonzero if nonzero.size >= 100 else finite
    if not values.size:
        return 0.0, 1.0
    low, high = np.percentile(values, (1, 99))
    return (float(low), float(high if high > low else low + 1))


def plane(image: np.ndarray, mask: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray, int]:
    other = tuple(index for index in range(3) if index != axis)
    index = int(np.argmax(mask.sum(axis=other)))
    image_slice = np.take(image, index, axis=axis).T
    mask_slice = np.take(mask, index, axis=axis).T
    return image_slice, mask_slice, index


def overlay_figure(case_id: str, image: np.ndarray, mask: np.ndarray, output: Path) -> None:
    low, high = display_limits(image)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, label, panel in zip((0, 1, 2), ("sagittal", "coronal", "axial"), axes, strict=True):
        image_slice, mask_slice, index = plane(image, mask, axis)
        panel.imshow(image_slice, cmap="gray", origin="lower", vmin=low, vmax=high)
        panel.contour(mask_slice.astype(float), levels=[0.5], colors=["#ff3b30"], linewidths=1.0)
        panel.imshow(np.ma.masked_where(~mask_slice, mask_slice), cmap="autumn", alpha=0.25, origin="lower", vmin=0, vmax=1)
        panel.set_title(f"{label} axis={axis}, index={index}")
        panel.axis("off")
    figure.suptitle(f"{case_id}: source MRI with pancreas-mask overlay")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def dice(first: np.ndarray, second: np.ndarray) -> float:
    denominator = int(first.sum()) + int(second.sum())
    return 1.0 if denominator == 0 else float(2 * np.logical_and(first, second).sum() / denominator)


def duplicate_figure(group_id: str, image: np.ndarray, first: np.ndarray, second: np.ndarray, labels: tuple[str, str], output: Path) -> None:
    disagreement = np.logical_xor(first, second)
    if disagreement.any():
        z = int(np.argmax(disagreement.sum(axis=(0, 1))))
    else:
        z = int(np.argmax((first | second).sum(axis=(0, 1))))
    low, high = display_limits(image)
    image_slice = image[:, :, z].T
    first_slice, second_slice = first[:, :, z].T, second[:, :, z].T
    difference = np.zeros((*image_slice.shape, 4), dtype=float)
    difference[first_slice & second_slice] = [1.0, 1.0, 0.0, 0.65]
    difference[first_slice & ~second_slice] = [0.1, 0.3, 1.0, 0.85]
    difference[second_slice & ~first_slice] = [1.0, 0.1, 0.1, 0.85]
    figure, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for panel in axes:
        panel.imshow(image_slice, cmap="gray", origin="lower", vmin=low, vmax=high)
        panel.axis("off")
    axes[0].set_title("identical source image")
    axes[1].imshow(np.ma.masked_where(~first_slice, first_slice), cmap="Blues", alpha=0.65, origin="lower", vmin=0, vmax=1)
    axes[1].set_title(labels[0])
    axes[2].imshow(np.ma.masked_where(~second_slice, second_slice), cmap="Reds", alpha=0.65, origin="lower", vmin=0, vmax=1)
    axes[2].set_title(labels[1])
    axes[3].imshow(difference, origin="lower")
    axes[3].set_title("yellow=both, blue=first, red=second")
    figure.suptitle(f"{group_id}: annotation disagreement, axial z={z}")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t2-zip", type=Path, default=Path("data/raw/panSegData/Pancreas_MRI_Dataset/t2.zip"))
    parser.add_argument("--audit-dir", type=Path, default=Path("reports/data_audit/pansegdata_t2"))
    args = parser.parse_args()
    qc_rows = list(csv.DictReader((args.audit_dir / "human_qc_selection_v1.csv").open()))
    duplicates = json.loads((args.audit_dir / "duplicate_groups_v1.json").read_text())["image_content_duplicate_groups"]
    with zipfile.ZipFile(args.t2_zip) as archive:
        pairs, diagnostics = pair_archive_members(archive.namelist())
        if diagnostics["paired_count"] != 382:
            raise RuntimeError(f"Expected 382 pairs, found {diagnostics}")
        with tempfile.TemporaryDirectory(prefix="pansegdata_t2_qc_") as temp_name:
            temp = Path(temp_name)
            for row in qc_rows:
                case_id = row["case_id"]
                image_path, mask_path = temp / "image.nii.gz", temp / "mask.nii.gz"
                materialise(archive, pairs[case_id]["image_member"], image_path)
                materialise(archive, pairs[case_id]["mask_member"], mask_path)
                image = np.asanyarray(nib.load(str(image_path)).dataobj)
                mask = np.asanyarray(nib.load(str(mask_path)).dataobj) > 0
                overlay_figure(case_id, image, mask, args.audit_dir / "figures" / f"{case_id}_orthogonal_overlay.png")
                image_path.unlink(); mask_path.unlink()
            analyses = []
            for group in duplicates:
                first_id, second_id = group["case_ids"]
                paths = {}
                for case_id in (first_id, second_id):
                    for role in ("image", "mask"):
                        path = temp / f"{case_id}_{role}.nii.gz"
                        materialise(archive, pairs[case_id][f"{role}_member"], path)
                        paths[(case_id, role)] = path
                image = np.asanyarray(nib.load(str(paths[(first_id, "image")])).dataobj)
                first = np.asanyarray(nib.load(str(paths[(first_id, "mask")])).dataobj) > 0
                second = np.asanyarray(nib.load(str(paths[(second_id, "mask")])).dataobj) > 0
                disagreement = np.logical_xor(first, second)
                analysis = {
                    "group_id": group["group_id"], "case_ids": [first_id, second_id],
                    "mask_dice": dice(first, second),
                    "first_mask_voxels": int(first.sum()), "second_mask_voxels": int(second.sum()),
                    "intersection_voxels": int(np.logical_and(first, second).sum()),
                    "disagreement_voxels": int(disagreement.sum()),
                    "figure_path": str((args.audit_dir / "figures" / f"{group['group_id']}_mask_disagreement.png").as_posix()),
                    "review_status": "PENDING_INDEPENDENT_REVIEW",
                }
                analyses.append(analysis)
                duplicate_figure(
                    group["group_id"], image, first, second, (first_id, second_id),
                    args.audit_dir / "figures" / f"{group['group_id']}_mask_disagreement.png",
                )
                for path in paths.values():
                    path.unlink(missing_ok=True)
    (args.audit_dir / "duplicate_mask_difference_v1.json").write_text(json.dumps({"groups": analyses}, indent=2) + "\n")
    print(f"Rendered {len(qc_rows)} QC overlays and {len(duplicates)} duplicate comparisons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
