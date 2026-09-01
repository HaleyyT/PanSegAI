#!/usr/bin/env python3
"""Read-only, reproducible audit for Medical Segmentation Decathlon Task07.

The script never writes beneath the supplied dataset root.  Results are written to
``--output-dir`` and are deliberately case-level so a patient-level split can be
frozen later without rediscovering metadata.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import math
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes
from scipy.ndimage import label as connected_components

EXPECTED_LABELS = {0, 1, 2}
PERCENTILES = (0.5, 1, 5, 50, 95, 99, 99.5)
HIGH_ANISOTROPY_THRESHOLD = 3.0


# ---------------------------------------------------------------------------
# DATA-01: read-only Task07 inventory, integrity, and morphology primitives
# ---------------------------------------------------------------------------
def case_id(path: str | Path) -> str:
    """Return a NIfTI stem, handling the compound .nii.gz extension."""
    name = Path(path).name
    return name[:-7] if name.endswith(".nii.gz") else Path(name).stem


def nifti_paths(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_file() and p.name.endswith((".nii", ".nii.gz")))


def duplicate_ids(paths: list[Path]) -> list[str]:
    counts = Counter(case_id(path) for path in paths)
    return sorted(key for key, value in counts.items() if value > 1)


def pair_cases(images: list[Path], masks: list[Path]) -> tuple[list[tuple[str, Path, Path]], list[str], list[str], list[str]]:
    """Match image/mask names exactly; callers must treat any difference as fatal."""
    image_map = {case_id(path): path for path in images}
    mask_map = {case_id(path): path for path in masks}
    missing_masks = sorted(image_map.keys() - mask_map.keys())
    missing_images = sorted(mask_map.keys() - image_map.keys())
    common = sorted(image_map.keys() & mask_map.keys())
    duplicates = sorted(set(duplicate_ids(images) + duplicate_ids(masks)))
    return [(key, image_map[key], mask_map[key]) for key in common], missing_masks, missing_images, duplicates


def spacing_from_affine(affine: np.ndarray) -> tuple[float, float, float]:
    return tuple(float(value) for value in np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))


def geometry_issues(image: nib.spatialimages.SpatialImage, mask: nib.spatialimages.SpatialImage, tolerance: float = 1e-5) -> list[str]:
    issues: list[str] = []
    if image.shape[:3] != mask.shape[:3]:
        issues.append("shape_mismatch")
    if not np.allclose(image.affine, mask.affine, atol=tolerance, rtol=0):
        issues.append("affine_mismatch")
    spacing = spacing_from_affine(image.affine)
    if not all(math.isfinite(value) and value > 0 for value in spacing):
        issues.append("invalid_spacing")
    return issues


def valid_label_ids(values: np.ndarray) -> tuple[list[int], list[int]]:
    labels = sorted(int(value) for value in np.unique(values))
    return labels, sorted(set(labels) - EXPECTED_LABELS)


def volume_cm3(voxels: int, spacing_mm: tuple[float, float, float]) -> float:
    return voxels * float(np.prod(spacing_mm)) / 1000.0


def label_morphology(mask: np.ndarray, label_value: int) -> dict[str, Any]:
    """Describe, but never clean, label morphology in native voxel space."""
    foreground = mask == label_value
    voxel_count = int(np.count_nonzero(foreground))
    if not voxel_count:
        return {"component_count": 0, "largest_component_fraction": 0.0,
                "small_components_le_10_voxels": 0, "bbox_dimensions_voxels": [0, 0, 0],
                "extent_fraction_xyz": [0.0, 0.0, 0.0]}
    labelled, component_count = connected_components(foreground)
    component_sizes = np.bincount(labelled.ravel())[1:]
    coordinates = np.argwhere(foreground); lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
    dimensions = (upper - lower + 1).astype(int)
    return {"component_count": int(component_count), "largest_component_fraction": float(component_sizes.max() / voxel_count),
            "small_components_le_10_voxels": int(np.count_nonzero(component_sizes <= 10)),
            "bbox_dimensions_voxels": dimensions.tolist(),
            "extent_fraction_xyz": (dimensions / np.asarray(mask.shape[:3])).astype(float).tolist()}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summary(values: list[float]) -> dict[str, float | None]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if not finite.size:
        return {"min": None, "median": None, "max": None, "mean": None, "p05": None, "p95": None}
    return {"min": float(finite.min()), "median": float(np.median(finite)), "max": float(finite.max()), "mean": float(finite.mean()), "p05": float(np.percentile(finite, 5)), "p95": float(np.percentile(finite, 95))}


def audit_case(identifier: str, image_path: Path, mask_path: Path) -> dict[str, Any]:
    image = nib.load(image_path)
    mask = nib.load(mask_path)
    issues = geometry_issues(image, mask)
    image_data = np.asanyarray(image.dataobj)
    mask_data = np.asanyarray(mask.dataobj)
    spacing = spacing_from_affine(image.affine)
    finite = image_data[np.isfinite(image_data)]
    labels, invalid = valid_label_ids(mask_data)
    pancreas = int(np.count_nonzero(mask_data == 1))
    tumour = int(np.count_nonzero(mask_data == 2))
    foreground = pancreas + tumour
    voxel_mm3 = float(np.prod(spacing))
    pancreas_morphology, tumour_morphology = label_morphology(mask_data, 1), label_morphology(mask_data, 2)
    foreground_morphology = label_morphology(mask_data > 0, True)
    if invalid:
        issues.append("invalid_label_ids")
    anisotropy = max(spacing) / min(spacing) if min(spacing) > 0 else float("inf")
    return {
        "case_id": identifier, "image_path": str(image_path), "mask_path": str(mask_path),
        "duplicate_image_group_id": None,
        "image_shape_xyz": list(image.shape[:3]), "mask_shape_xyz": list(mask.shape[:3]),
        "image_dtype": str(image.get_data_dtype()), "mask_dtype": str(mask.get_data_dtype()),
        "spacing_mm_xyz": list(spacing), "fov_mm_xyz": [float(a * b) for a, b in zip(image.shape[:3], spacing)],
        "voxel_volume_mm3": voxel_mm3, "slice_count": int(image.shape[2]), "anisotropy": anisotropy,
        "image_axis_codes": list(aff2axcodes(image.affine)), "mask_axis_codes": list(aff2axcodes(mask.affine)),
        "image_origin_mm": [float(v) for v in image.affine[:3, 3]], "mask_origin_mm": [float(v) for v in mask.affine[:3, 3]],
        "image_affine": image.affine.round(7).tolist(), "mask_affine": mask.affine.round(7).tolist(),
        "intensity": {"min": float(finite.min()) if finite.size else None, "max": float(finite.max()) if finite.size else None,
                      "mean": float(finite.mean()) if finite.size else None, "median": float(np.median(finite)) if finite.size else None,
                      "std": float(finite.std()) if finite.size else None,
                      "percentiles": {str(p): float(np.percentile(finite, p)) if finite.size else None for p in PERCENTILES},
                      "nan_count": int(np.isnan(image_data).sum()), "inf_count": int(np.isinf(image_data).sum())},
        "label_ids": labels, "invalid_label_ids": invalid, "pancreas_voxels": pancreas, "tumour_voxels": tumour,
        "foreground_voxels_1_plus_2": foreground, "pancreas_volume_cm3": volume_cm3(pancreas, spacing),
        "tumour_volume_cm3": volume_cm3(tumour, spacing), "foreground_volume_cm3": volume_cm3(foreground, spacing),
        "foreground_fraction": foreground / float(np.prod(image.shape[:3])), "foreground_components": foreground_morphology["component_count"],
        "pancreas_morphology": pancreas_morphology, "tumour_morphology": tumour_morphology,
        "combined_foreground_morphology": foreground_morphology,
        "empty_pancreas": pancreas == 0, "empty_tumour": tumour == 0, "issues": issues,
        "image_sha256": sha256(image_path), "mask_sha256": sha256(mask_path),
    }


def flag_outliers(cases: list[dict[str, Any]]) -> None:
    for field in ("anisotropy", "slice_count", "pancreas_volume_cm3", "tumour_volume_cm3"):
        values = np.asarray([case[field] for case in cases], dtype=float)
        q1, q3 = np.percentile(values, [25, 75]); iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        for case in cases:
            if case[field] < low or case[field] > high:
                case["issues"].append(f"{field}_iqr_outlier")
        # Explicitly flag extreme anisotropy even if all scans share it.
        if field == "anisotropy":
            for case in cases:
                if case[field] > HIGH_ANISOTROPY_THRESHOLD:
                    case["issues"].append("extreme_anisotropy")


def flag_duplicate_content(cases: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Flag byte-identical images/masks under different case IDs as leakage risks."""
    image_groups: dict[str, list[dict[str, Any]]] = {}
    mask_groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        image_groups.setdefault(case["image_sha256"], []).append(case)
        mask_groups.setdefault(case["mask_sha256"], []).append(case)
    duplicate_images = {digest: sorted(case["case_id"] for case in group) for digest, group in image_groups.items() if len(group) > 1}
    duplicate_masks = {digest: sorted(case["case_id"] for case in group) for digest, group in mask_groups.items() if len(group) > 1}
    for group_index, digest in enumerate(sorted(duplicate_images), 1):
        group = image_groups[digest]
        if len(group) > 1:
            group_id = f"MSD_DUP_{group_index:03d}"
            for case in group:
                case["issues"].append("duplicate_image_content_hash")
                case["duplicate_image_group_id"] = group_id
    for group in mask_groups.values():
        if len(group) > 1:
            for case in group: case["issues"].append("duplicate_mask_content_hash")
    return {"image": duplicate_images, "mask": duplicate_masks}


def write_csv(cases: list[dict[str, Any]], path: Path) -> None:
    fields = ["case_id", "duplicate_image_group_id", "image_path", "mask_path", "image_shape_xyz", "mask_shape_xyz", "spacing_mm_xyz", "fov_mm_xyz", "slice_count", "anisotropy", "voxel_volume_mm3", "image_dtype", "mask_dtype", "image_axis_codes", "mask_axis_codes", "pancreas_voxels", "tumour_voxels", "foreground_voxels_1_plus_2", "pancreas_volume_cm3", "tumour_volume_cm3", "foreground_volume_cm3", "foreground_fraction", "foreground_components", "pancreas_morphology", "tumour_morphology", "combined_foreground_morphology", "label_ids", "invalid_label_ids", "empty_pancreas", "empty_tumour", "issues", "image_sha256", "mask_sha256"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for case in cases:
            writer.writerow({field: json.dumps(case[field]) if isinstance(case[field], (list, dict)) else case[field] for field in fields})


def save_qc(case: dict[str, Any], output: Path, reason: str = "Representative QC case") -> None:
    image, mask = nib.load(case["image_path"]), nib.load(case["mask_path"])
    data, labels = np.asanyarray(image.dataobj), np.asanyarray(mask.dataobj)
    center = np.argwhere(labels > 0).mean(axis=0).astype(int) if np.any(labels > 0) else np.asarray(data.shape[:3]) // 2
    views = [(data[:, :, center[2]], labels[:, :, center[2]], "axial"), (data[:, center[1], :], labels[:, center[1], :], "coronal"), (data[center[0], :, :], labels[center[0], :, :], "sagittal")]
    fig, axes = plt.subplots(3, 3, figsize=(16, 13), constrained_layout=True)
    low, high = np.percentile(data[np.isfinite(data)], [1, 99])
    for ax, (plane, seg, name) in zip(axes[0], views):
        ax.imshow(np.rot90(plane), cmap="gray", vmin=low, vmax=high); ax.set_title(f"{name}: CT") ; ax.axis("off")
    for ax, (plane, seg, name) in zip(axes[1], views):
        ax.imshow(np.rot90(plane), cmap="gray", vmin=low, vmax=high)
        ax.contour(np.rot90(seg == 1), levels=[0.5], colors=["lime"], linewidths=0.8)
        ax.contour(np.rot90(seg == 2), levels=[0.5], colors=["magenta"], linewidths=0.8)
        ax.set_title(f"{name}: overlay"); ax.axis("off")
    z_indices = np.clip(center[2] + np.array([-2, 0, 2]), 0, data.shape[2] - 1)
    for ax, z_index in zip(axes[2], z_indices):
        ax.imshow(np.rot90(data[:, :, z_index]), cmap="gray", vmin=low, vmax=high)
        ax.contour(np.rot90(labels[:, :, z_index] == 1), levels=[0.5], colors=["lime"], linewidths=0.8)
        ax.contour(np.rot90(labels[:, :, z_index] == 2), levels=[0.5], colors=["magenta"], linewidths=0.8)
        ax.set_title(f"axial overlay z={z_index}"); ax.axis("off")
    fig.suptitle(f"{case['case_id']} | {reason}\nshape={case['image_shape_xyz']} | spacing mm={np.round(case['spacing_mm_xyz'], 3).tolist()} | slices={case['slice_count']} | label 1 pancreas={case['pancreas_volume_cm3']:.2f} cm³ | label 2 tumour={case['tumour_volume_cm3']:.2f} cm³ | combined={case['foreground_volume_cm3']:.2f} cm³\ngreen: pancreas label 1; magenta: tumour label 2", fontsize=11)
    fig.savefig(output, dpi=160); plt.close(fig)


def report(summary_data: dict[str, Any]) -> str:
    s, cases = summary_data["structure"], summary_data["cases"]
    warnings = sum(bool(case["issues"]) for case in cases)
    issue_counts = Counter(issue for case in cases for issue in case["issues"])
    provenance = summary_data.get("audit_provenance", {})
    assessment = "PASS" if not warnings and not s["missing_masks"] and not s["missing_images"] else "PASS WITH WARNINGS"
    if s["missing_masks"] or s["missing_images"] or s["duplicates"] or s["unreadable"] or any(s.get("duplicate_content_hashes", {}).values()): assessment = "NOT READY"
    stats = {key: summary([case[key] for case in cases]) for key in ("anisotropy", "slice_count", "pancreas_volume_cm3", "tumour_volume_cm3", "foreground_fraction")}
    return f"""# MSD Task07 Pancreas raw-data audit

## Assessment: {assessment}

This audit was read-only: no raw NIfTI or metadata file was changed. It analysed {len(cases)} labelled cases. {warnings} case(s) were flagged by statistical/acquisition screening; inspect `flagged_cases.csv` and the representative human-QC evidence in `qc_manual_review.csv`. A flag is not automatic exclusion or proof of corruption.

Audit timestamp (UTC): `{provenance.get('audit_timestamp_utc', 'not recorded')}`. Expected labels: `{provenance.get('configuration', {}).get('expected_label_ids', sorted(EXPECTED_LABELS))}`; high-anisotropy rule: ratio > `{provenance.get('configuration', {}).get('high_anisotropy_ratio_gt', HIGH_ANISOTROPY_THRESHOLD)}`; outliers: Tukey fences.

## A. Structure and readability

- Expected / actual: training {s['expected_training']} / {s['imagesTr']} images, {s['labelsTr']} labels; challenge test {s['expected_test']} / {s['imagesTs']} images.
- Exact image-mask pairs: {len(cases)}. Missing masks: {s['missing_masks'] or 'none'}; missing images: {s['missing_images'] or 'none'}; duplicate IDs: {s['duplicates'] or 'none'}; unreadable: {s['unreadable'] or 'none'}.
- Duplicate content hashes: images `{s.get('duplicate_content_hashes', {}).get('image', {}) or 'none'}`; masks `{s.get('duplicate_content_hashes', {}).get('mask', {}) or 'none'}`. Any such duplicate is a potential split-leakage/source-annotation issue and is not automatically removed.
- `dataset.json` declares CT, 3D, labels 0 background / 1 pancreas / 2 cancer, and reference `{s['reference']}`. DICOM-level scanner, vendor, protocol, and per-patient institution metadata are not available in NIfTI/dataset.json.

## B–F. Geometry, intensities, labels, and outliers

| measure | min | median | max |
|---|---:|---:|---:|
| anisotropy ratio | {stats['anisotropy']['min']:.3g} | {stats['anisotropy']['median']:.3g} | {stats['anisotropy']['max']:.3g} |
| slices | {stats['slice_count']['min']:.0f} | {stats['slice_count']['median']:.0f} | {stats['slice_count']['max']:.0f} |
| pancreas volume (cm³) | {stats['pancreas_volume_cm3']['min']:.3g} | {stats['pancreas_volume_cm3']['median']:.3g} | {stats['pancreas_volume_cm3']['max']:.3g} |
| tumour volume (cm³) | {stats['tumour_volume_cm3']['min']:.3g} | {stats['tumour_volume_cm3']['median']:.3g} | {stats['tumour_volume_cm3']['max']:.3g} |
| foreground fraction | {stats['foreground_fraction']['min']:.3g} | {stats['foreground_fraction']['median']:.3g} | {stats['foreground_fraction']['max']:.3g} |

Per-case shape, FOV, orientation, origin, affine, CT intensity percentiles, label counts, connected components, and hashes are in `case_metadata.csv` / `dataset_summary.json`. Image-mask physical-space equality is checked by affine as well as shape.

### Current flag counts

- High anisotropy: {issue_counts['extreme_anisotropy']}; anisotropy Tukey outliers: {issue_counts['anisotropy_iqr_outlier']}; slice-count Tukey outliers: {issue_counts['slice_count_iqr_outlier']}.
- Pancreas-volume (label 1) Tukey outliers: {issue_counts['pancreas_volume_cm3_iqr_outlier']}; tumour-volume (label 2) Tukey outliers: {issue_counts['tumour_volume_cm3_iqr_outlier']}.

### Morphology and failure-analysis covariates

For label 1 pancreas, label 2 tumour, and combined foreground (1+2), metadata records connected-component count, largest-component fraction, count of components ≤10 voxels, bounding-box dimensions, and extent relative to image dimensions. The connectivity convention is SciPy's default cross-shaped (6-connected in 3D). These are descriptive covariates for later failure analysis; no component was removed or mask changed.

## G. Label compatibility decision

Original Task07 has 0 background, 1 pancreatic parenchyma, 2 mass/cancer. A binary whole-pancreas target would be the reversible mapping `{{0: 0, 1: 1, 2: 1}}`. Keep this mapping configurable: merging changes the target for every tumour voxel and must be harmonised deliberately with AMOS or another dataset. This audit does not merge or rewrite labels.

## H–I. Evidence-based preprocessing recommendations

- Preserve original metadata. Canonical orientation and resampling are prospective pipeline choices, not raw-data operations.
- Use the observed spacing distribution in `dataset_summary.json` to choose a target spacing; investigate flagged anisotropic scans before selecting it. nnU-Net normally derives spacing, patch size, normalisation, and 2D/3D configuration from fingerprints, but this does not replace this audit or target harmonisation decision.
- CT percentiles are recorded before choosing clipping. Select a training-only intensity policy only after reviewing them. The small foreground fraction supports foreground-aware patch sampling; available 3D geometry supports evaluating a patch-based 3D baseline subject to GPU planning.

## J–L. Generalisation and protocol readiness

The named source is Memorial Sloan Kettering Cancer Center, but no case-level centre/scanner/protocol fields are recoverable. Task07 alone cannot substantiate multi-centre generalisation. The official `imagesTs` set is unlabeled and must not become an internal labelled test set. Future splits must use the exported unique labelled IDs at patient/case level—never slices—and be frozen with seed, mapping, and provenance.

## Next steps

1. **DATA-02 (separate task):** a human reviewer must assess the eight representative QC figures and explicitly record the result; no automatic pass/fail is valid.
2. Later tasks may consider target harmonisation, experimental splitting, and baseline preparation only after their own evidence and approvals; none is performed by this audit.
"""


def run(dataset_root: Path, output_dir: Path) -> int:
    dataset_root, output_dir = dataset_root.resolve(), output_dir.resolve()
    required = [dataset_root / name for name in ("dataset.json", "imagesTr", "labelsTr", "imagesTs")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        logging.error("Dataset root is incomplete; missing: %s", ", ".join(missing)); return 2
    metadata = json.loads((dataset_root / "dataset.json").read_text())
    images, masks, tests = (nifti_paths(dataset_root / name) for name in ("imagesTr", "labelsTr", "imagesTs"))
    pairs, missing_masks, missing_images, duplicates = pair_cases(images, masks)
    structure = {"expected_training": metadata.get("numTraining"), "expected_test": metadata.get("numTest"), "imagesTr": len(images), "labelsTr": len(masks), "imagesTs": len(tests), "missing_masks": missing_masks, "missing_images": missing_images, "duplicates": duplicates, "unreadable": [], "unexpected_files": sorted(str(p.relative_to(dataset_root)) for p in dataset_root.rglob("*") if p.is_file() and not p.name.endswith((".nii", ".nii.gz", ".json"))), "reference": metadata.get("reference", "not stated")}
    if missing_masks or missing_images or duplicates:
        logging.error("Unsafe image/mask pairing: missing masks=%s, missing images=%s, duplicate IDs=%s", missing_masks, missing_images, duplicates); return 2
    cases = []
    for index, (identifier, image_path, mask_path) in enumerate(pairs, 1):
        try:
            cases.append(audit_case(identifier, image_path, mask_path))
        except Exception as exc:
            structure["unreadable"].append({"case_id": identifier, "error": str(exc)})
            logging.exception("Unreadable case %s", identifier)
        if index % 25 == 0 or index == len(pairs): logging.info("Audited %d/%d labelled cases", index, len(pairs))
    if structure["unreadable"]: return 2
    flag_outliers(cases)
    duplicate_content = flag_duplicate_content(cases)
    output_dir.mkdir(parents=True, exist_ok=True); figures = output_dir / "figures"; figures.mkdir(exist_ok=True)
    selected = {
        min(cases, key=lambda c: c["foreground_voxels_1_plus_2"])["case_id"],
        max(cases, key=lambda c: c["foreground_voxels_1_plus_2"])["case_id"],
        min(cases, key=lambda c: abs(c["foreground_volume_cm3"] - np.median([x["foreground_volume_cm3"] for x in cases])))["case_id"],
        max(cases, key=lambda c: c["anisotropy"])["case_id"],
    }
    # Add one deterministic suspicious case, rather than producing a plot for every
    # statistical flag. All flagged cases remain recorded in flagged_cases.csv.
    suspicious = [case for case in cases if case["issues"]]
    if suspicious:
        selected.add(sorted(suspicious, key=lambda c: (-len(c["issues"]), c["case_id"]))[0]["case_id"])
    for case in cases:
        if case["case_id"] in selected: save_qc(case, figures / f"{case['case_id']}.png")
    structure["selected_qc_cases"] = sorted(selected)
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = "UNKNOWN"
    structure["duplicate_content_hashes"] = duplicate_content
    dataset_summary = {"audit_provenance": {"audit_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "script": "scripts/audit_msd_task07.py", "git_commit": git_commit, "raw_data_policy": "read-only", "configuration": {"expected_label_ids": sorted(EXPECTED_LABELS), "high_anisotropy_ratio_gt": HIGH_ANISOTROPY_THRESHOLD, "outlier_rule": "Tukey Q1-1.5*IQR to Q3+1.5*IQR", "component_connectivity": "scipy.ndimage.label default cross-shaped connectivity (6-connected in 3D)", "tiny_component_rule": "component voxel count <= 10"}}, "dataset_root": str(dataset_root), "dataset_json": metadata, "structure": structure, "case_count": len(cases), "distribution_summary": {field: summary([case[field] for case in cases]) for field in ("anisotropy", "slice_count", "pancreas_volume_cm3", "tumour_volume_cm3", "foreground_volume_cm3", "foreground_fraction")}, "available_labelled_case_ids": [case["case_id"] for case in cases], "cases": cases}
    (output_dir / "dataset_summary.json").write_text(json.dumps(dataset_summary, indent=2, allow_nan=False) + "\n")
    write_csv(cases, output_dir / "case_metadata.csv")
    flagged = [case for case in cases if case["issues"]]; write_csv(flagged, output_dir / "flagged_cases.csv")
    (output_dir / "available_labelled_case_ids.json").write_text(json.dumps(dataset_summary["available_labelled_case_ids"], indent=2) + "\n")
    (output_dir / "audit_report.md").write_text(report(dataset_summary))
    logging.info("Audit complete. Outputs: %s", output_dir); return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Task07_Pancreas root; it is never modified")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/data_audit/msd_task07"))
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args(); logging.basicConfig(level=args.log_level, format="%(levelname)s: %(message)s")
    return run(args.dataset_root, args.output_dir)


if __name__ == "__main__": raise SystemExit(main())
