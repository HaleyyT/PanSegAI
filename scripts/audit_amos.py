#!/usr/bin/env python3
"""Read-only AMOS audit launcher using the shared NIfTI audit primitives.

No AMOS label ID is assumed. Read its accompanying documentation/dataset JSON,
then provide ``--pancreas-label`` explicitly.  The expected local location is
``data/raw/AMOS``; this script never downloads data or writes under that root.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes
from scipy.ndimage import label as connected_components

from audit_msd_task07 import case_id, geometry_issues, nifti_paths, pair_cases, sha256, spacing_from_affine, summary


# ---------------------------------------------------------------------------
# DATA-04: explicit-label, read-only AMOS audit; no label semantics are guessed
# ---------------------------------------------------------------------------
def audit(root: Path, output: Path, images_dir: str, labels_dir: str, pancreas_label: int) -> int:
    root = root.resolve(); images_path, labels_path = root / images_dir, root / labels_dir
    if not root.exists() or not images_path.is_dir() or not labels_path.is_dir():
        logging.error("AMOS is not available in the requested layout. Place it at %s with %s/ and %s/, or pass explicit directory names.", root, images_dir, labels_dir)
        return 2
    pairs, missing_masks, missing_images, duplicates = pair_cases(nifti_paths(images_path), nifti_paths(labels_path))
    if missing_masks or missing_images or duplicates:
        logging.error("Unsafe pairing: missing masks=%s, missing images=%s, duplicate IDs=%s", missing_masks, missing_images, duplicates)
        return 2
    cases, unreadable = [], []
    for identifier, image_file, mask_file in pairs:
        try:
            image, mask = nib.load(image_file), nib.load(mask_file); data, labels = np.asanyarray(image.dataobj), np.asanyarray(mask.dataobj)
            spacing = spacing_from_affine(image.affine); issues = geometry_issues(image, mask)
            primary = int(np.count_nonzero(labels == pancreas_label)); unique = sorted(int(v) for v in np.unique(labels))
            if primary == 0: issues.append("empty_pancreas_label")
            cases.append({"case_id": identifier, "image_path": str(image_file), "mask_path": str(mask_file), "image_shape_xyz": list(image.shape[:3]), "mask_shape_xyz": list(mask.shape[:3]), "spacing_mm_xyz": list(spacing), "slice_count": int(image.shape[2]), "anisotropy": max(spacing) / min(spacing), "image_axis_codes": list(aff2axcodes(image.affine)), "mask_axis_codes": list(aff2axcodes(mask.affine)), "image_dtype": str(image.get_data_dtype()), "mask_dtype": str(mask.get_data_dtype()), "label_ids": unique, "pancreas_label": pancreas_label, "pancreas_voxels": primary, "pancreas_volume_cm3": primary * float(np.prod(spacing)) / 1000, "foreground_components": int(connected_components(labels == pancreas_label)[1]), "intensity_min": float(np.nanmin(data)), "intensity_max": float(np.nanmax(data)), "intensity_mean": float(np.nanmean(data)), "nan_count": int(np.isnan(data).sum()), "inf_count": int(np.isinf(data).sum()), "issues": issues, "image_sha256": sha256(image_file), "mask_sha256": sha256(mask_file)})
        except Exception as exc:
            unreadable.append({"case_id": identifier, "error": str(exc)})
    output.mkdir(parents=True, exist_ok=True)
    fields = list(cases[0]) if cases else ["case_id"]
    for filename, rows in (("case_metadata.csv", cases), ("flagged_cases.csv", [c for c in cases if c["issues"]])):
        with (output / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
            for row in rows: writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
    payload = {"dataset": "AMOS", "dataset_root": str(root), "pancreas_label_configured": pancreas_label, "case_count": len(cases), "unreadable": unreadable, "missing_masks": missing_masks, "missing_images": missing_images, "duplicates": duplicates, "distribution_summary": {key: summary([c[key] for c in cases]) for key in ("anisotropy", "slice_count", "pancreas_volume_cm3")}, "metadata_limitations": "NIfTI and filenames do not establish centre, vendor, protocol, MRI sequence, or modality. Read authoritative accompanying metadata; do not infer absent fields.", "cases": cases}
    (output / "dataset_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    (output / "audit_report.md").write_text("# AMOS raw-data audit\n\n" + ("PASS WITH WARNINGS" if unreadable or missing_masks or missing_images or duplicates else "PASS") + f"\n\nRead-only audit of {len(cases)} paired cases. Pancreas label was explicitly configured as {pancreas_label}; confirm it against the AMOS documentation before interpreting volumes. CT/MRI modality and sequence are not inferred by this tool.\n")
    logging.info("AMOS audit complete: %s", output); return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, nargs="?", default=Path("data/raw/AMOS"))
    parser.add_argument("--images-dir", default="imagesTr"); parser.add_argument("--labels-dir", default="labelsTr")
    parser.add_argument("--pancreas-label", type=int, required=True, help="Verified AMOS pancreas label ID; never guessed")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/data_audit/amos"))
    args = parser.parse_args(); logging.basicConfig(level="INFO", format="%(levelname)s: %(message)s")
    return audit(args.dataset_root, args.output_dir, args.images_dir, args.labels_dir, args.pancreas_label)


if __name__ == "__main__": raise SystemExit(main())
