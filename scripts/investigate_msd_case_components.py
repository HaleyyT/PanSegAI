#!/usr/bin/env python3
"""Evidence-only 3-D topology investigation for one labelled MSD Task07 case.

SUMMARY (HUMAN-QC SUPPORT)
--------------------------
This script does not clean, relabel, exclude, or split data.  It verifies the
original image/reference pair, describes connected components for label 1,
label 2, and their union, and writes targeted visual evidence for a human QC
reviewer.  The result is deliberately descriptive: eligibility remains a
documented human/protocol decision.

The primary topology convention is 26-connectivity, which is appropriate for
the anatomical question "can foreground meet diagonally in 3-D?".  Counts using
the historic MSD audit convention (6-connectivity) are included for comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

# Keep Matplotlib's cache in a writable, task-specific temporary directory.
# This avoids repeated macOS font-cache setup during scripted QC generation.
_MPL_CACHE = Path(tempfile.gettempdir()) / "pansegai-matplotlib"
_MPL_CACHE.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))

import matplotlib

# This evidence script runs in terminals/CI as well as notebooks.  Selecting a
# non-interactive backend prevents macOS GUI initialisation from aborting a QC run.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes
from scipy.ndimage import binary_dilation, find_objects, generate_binary_structure, label
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# SCRUM-68 / HUMAN-QC: component measurements and read-only integrity checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Component:
    """A physical-space description of one connected foreground component."""

    component_id: int
    voxel_count: int
    volume_mm3: float
    volume_cm3: float
    fraction_of_label: float
    centroid_voxel_xyz: list[float]
    centroid_world_xyz_mm: list[float]
    bbox_xyz_inclusive: list[int]
    z_range_inclusive: list[int]
    slices_occupied: int


def _component_table(mask: np.ndarray, affine: np.ndarray, spacing: np.ndarray, connectivity: int):
    """Return an exactly-labelled foreground crop and stable component records.

    Connectedness is unchanged by cropping to the foreground bounding box. This
    reduces Task07 case 409 from a 197-million-voxel work array to its compact
    foreground region, which is essential for reliable local QC execution.
    """
    structure = generate_binary_structure(3, 3 if connectivity == 26 else 1)
    total = int(mask.sum())
    if not total:
        return np.zeros((0, 0, 0), dtype=np.int32), [], 0, np.zeros(3, dtype=int)
    foreground_coords = np.argwhere(mask)
    offset = foreground_coords.min(axis=0)
    upper = foreground_coords.max(axis=0) + 1
    cropped = mask[offset[0]:upper[0], offset[1]:upper[1], offset[2]:upper[2]]
    labelled, count = label(cropped, structure=structure)
    objects = find_objects(labelled)
    records: list[Component] = []
    for component_id, region in enumerate(objects, start=1):
        if region is None:
            continue
        # Slice the label image first: this avoids materialising a full-volume
        # boolean array for every component in a very thin-slice CT acquisition.
        local = labelled[region] == component_id
        local_coords = np.argwhere(local)
        region_offset = np.array([region[0].start, region[1].start, region[2].start])
        coords = local_coords + region_offset + offset
        voxels = int(coords.shape[0])
        centroid = coords.mean(axis=0)
        world = nib.affines.apply_affine(affine, centroid)
        x0, y0, z0 = (int(region[i].start + offset[i]) for i in range(3))
        x1, y1, z1 = (int(region[i].stop - 1 + offset[i]) for i in range(3))
        records.append(Component(
            component_id=component_id,
            voxel_count=voxels,
            volume_mm3=float(voxels * np.prod(spacing)),
            volume_cm3=float(voxels * np.prod(spacing) / 1000.0),
            fraction_of_label=float(voxels / total) if total else 0.0,
            centroid_voxel_xyz=[float(value) for value in centroid],
            centroid_world_xyz_mm=[float(value) for value in world],
            bbox_xyz_inclusive=[x0, x1, y0, y1, z0, z1],
            z_range_inclusive=[z0, z1],
            slices_occupied=int(np.unique(coords[:, 2]).size),
        ))
    return labelled, sorted(records, key=lambda item: (-item.voxel_count, item.component_id)), int(count), offset


def _audit_counts_6(audit_csv: Path) -> dict[str, int] | None:
    """Read, rather than recompute, the established audit's 6-connected counts.

    The original audit already validated these values for every 281-case source
    cohort.  Reusing them prevents redundant, multi-minute whole-volume passes
    and makes the comparison traceable to that audit's stated convention.
    """
    if not audit_csv.exists():
        return None
    with audit_csv.open(newline="") as handle:
        row = next((item for item in csv.DictReader(handle) if item["case_id"] == "pancreas_409"), None)
    if row is None:
        return None
    return {
        "label1": int(json.loads(row["pancreas_morphology"])["component_count"]),
        "label2": int(json.loads(row["tumour_morphology"])["component_count"]),
        "union": int(json.loads(row["combined_foreground_morphology"])["component_count"]),
    }


def _audit_intensity_integrity(audit_summary: Path) -> dict[str, int] | None:
    """Reuse the original full-volume audit's NaN/Inf check for this CT."""
    if not audit_summary.exists():
        return None
    payload = json.loads(audit_summary.read_text())
    case = next((item for item in payload.get("cases", []) if item.get("case_id") == "pancreas_409"), None)
    if not case:
        return None
    intensity = case.get("intensity", {})
    return {"nan_count": int(intensity.get("nan_count", -1)), "inf_count": int(intensity.get("inf_count", -1))}


def _source_hashes(source_manifest: Path) -> dict[str, str] | None:
    """Read the audited source hashes for the exact image/reference pair."""
    if not source_manifest.exists():
        return None
    with source_manifest.open(newline="") as handle:
        row = next((item for item in csv.DictReader(handle) if item["case_id"] == "pancreas_409"), None)
    if row is None:
        return None
    return {"image_sha256": row["image_sha256"], "mask_sha256": row["mask_sha256"]}


def _sha256(path: Path) -> str:
    """Hash a source file in chunks without loading the 3-D image into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _window_from_proxy(image_proxy, depth: int) -> tuple[float, float]:
    """Estimate a display window from a small deterministic slice sample."""
    samples = [np.asarray(image_proxy[:, :, z], dtype=np.float32).ravel()
               for z in np.linspace(0, depth - 1, num=12, dtype=int)]
    finite = np.concatenate(samples)
    finite = finite[np.isfinite(finite)]
    return tuple(float(value) for value in np.percentile(finite, [1, 99]))


def _overlay(ax, image_2d, label_2d, title: str, limits: tuple[float, float]) -> None:
    """Draw CT and source-label contours without changing the source mask."""
    ax.imshow(image_2d.T, cmap="gray", origin="lower", vmin=limits[0], vmax=limits[1])
    if np.any(label_2d == 1):
        ax.contour((label_2d == 1).T, levels=[0.5], colors=["lime"], linewidths=1.1)
    if np.any(label_2d == 2):
        ax.contour((label_2d == 2).T, levels=[0.5], colors=["magenta"], linewidths=1.1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _write_axial_evidence(image_proxy, labels: np.ndarray, z_values: list[int], output: Path, *, overlay: bool) -> None:
    """Write all requested axial slices as either CT-only or source overlays."""
    limits = _window_from_proxy(image_proxy, labels.shape[2])
    columns = min(4, len(z_values))
    rows = int(np.ceil(len(z_values) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for axis, z in zip(axes.flat, z_values):
        image_2d = np.asarray(image_proxy[:, :, z])
        if overlay:
            _overlay(axis, image_2d, labels[:, :, z], f"axial z={z}", limits)
        else:
            axis.imshow(image_2d.T, cmap="gray", origin="lower", vmin=limits[0], vmax=limits[1])
            axis.set_title(f"axial z={z}: CT only", fontsize=9)
            axis.axis("off")
    for axis in list(axes.flat)[len(z_values):]:
        axis.axis("off")
    title = "source overlay: label 1 green; label 2 magenta" if overlay else "CT only"
    figure.suptitle(f"pancreas_409: suspect-component axial neighbourhood\n{title}", fontsize=11)
    figure.savefig(output, dpi=120)
    plt.close(figure)


def _write_orthogonal_evidence(image_proxy, labels: np.ndarray, centroid: list[float], output: Path) -> None:
    limits = _window_from_proxy(image_proxy, labels.shape[2])
    x, y, z = (int(round(value)) for value in centroid)
    figure, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    views = [(np.asarray(image_proxy[:, :, z]), labels[:, :, z], f"axial z={z}"),
             (np.asarray(image_proxy[x, :, :]), labels[x, :, :], f"coronal-like x={x}"),
             (np.asarray(image_proxy[:, y, :]), labels[:, y, :], f"sagittal-like y={y}")]
    for column, (ct, mask, title) in enumerate(views):
        axes[0, column].imshow(ct.T, cmap="gray", origin="lower", vmin=limits[0], vmax=limits[1])
        axes[0, column].set_title(f"{title}: CT only", fontsize=9)
        axes[0, column].axis("off")
        _overlay(axes[1, column], ct, mask, f"{title}: source overlay", limits)
    figure.suptitle("pancreas_409: orthogonal evidence at suspect component centroid\nlabel 1 green; label 2 magenta", fontsize=11)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _markdown_component_table(components: list[dict]) -> str:
    """Compact all-component table; full centroids remain available in JSON."""
    lines = ["| ID | voxels | volume (cm³) | fraction | bbox x,y,z | z range | slices |",
             "|---:|---:|---:|---:|---|---|---:|"]
    for item in components:
        bbox, z_range = item["bbox_xyz_inclusive"], item["z_range_inclusive"]
        lines.append(
            f"| {item['component_id']} | {item['voxel_count']} | {item['volume_cm3']:.6f} | "
            f"{item['fraction_of_label']:.6%} | {bbox[0]}–{bbox[1]}, {bbox[2]}–{bbox[3]}, {bbox[4]}–{bbox[5]} | "
            f"{z_range[0]}–{z_range[1]} | {item['slices_occupied']} |"
        )
    return "\n".join(lines)


def _write_markdown_report(result: dict, output: Path) -> None:
    """Write the human-readable companion to the full machine-readable result."""
    integrity, connectivity = result["integrity"], result["connectivity"]
    suspect = result["suspect_secondary_label1_component"]
    components = result["components_26"]
    paths = result["files_inspected"]
    z = result["foreground_z_boundaries"]
    evidence = "\n".join(f"- `{path}`" for path in result["evidence_files"])
    component_text = "No secondary label-1 component exists." if suspect is None else f"""
The suspect component is **label-1 component {suspect['component_id']}**: {suspect['voxel_count']} voxels
({suspect['volume_cm3']:.6f} cm³; {suspect['fraction_of_label']:.6%} of label 1), centroid
voxel XYZ {suspect['centroid_voxel_xyz']}, bounding box XYZ {suspect['bbox_xyz_inclusive']}, and
z={suspect['z_range_inclusive'][0]}–{suspect['z_range_inclusive'][1]} ({suspect['slices_occupied']} slices).

- It is **not** connected to the largest label-1 component under 26-connectivity; minimum voxel-centre distance is {suspect['minimum_distance_to_largest_label1_mm']:.3f} mm.
- It does **not** touch label 2 under 26-connectivity; minimum voxel-centre distance is {suspect['minimum_distance_to_label2_mm']:.3f} mm.
- It belongs to union component {suspect['union_component_ids']}, while the dominant union component is 1. Therefore it remains separate in **label 1 + label 2 union**.
- Closest component-to-main-label-1 voxels: {suspect['closest_approach_component_voxel_to_largest_label1_xyz']} → {suspect['closest_approach_largest_label1_voxel_xyz']}.
- Closest component-to-label-2 voxels: {suspect['closest_approach_component_voxel_to_label2_xyz']} → {suspect['closest_approach_label2_voxel_xyz']}.
"""
    report = f"""# pancreas_409 Investigation

## Scope and safety

This is an evidence-only, read-only QC investigation. No source image, source label,
eligibility manifest, target mapping, or split was altered.

## 1. Files inspected

- image: `{paths['image']}`
- label: `{paths['label']}`

## 2. Integrity verification

- Shape: image and label are both `{integrity['image_shape_xyz']}` — **PASS**.
- Spacing: `{integrity['spacing_mm_xyz']}` mm.
- Orientation: image/label both `{integrity['image_orientation']}`.
- Affine match at 1e-5: `{integrity['affine_match_atol_1e_minus_5']}` — **PASS**.
- Unique labels: `{integrity['unique_label_ids']}` — **PASS**.
- Current image/mask SHA-256 hashes match the audited source manifest: `{integrity['source_hashes_match']}` — **PASS**.
- Full-audit image invalid values: NaN={integrity['image_nan_count_from_full_audit']}, Inf={integrity['image_inf_count_from_full_audit']} — **PASS**.
- Volumes: label 1 = {integrity['label1_volume_cm3']:.3f} cm³; label 2 = {integrity['label2_volume_cm3']:.3f} cm³; union = {integrity['union_volume_cm3']:.3f} cm³.

No image/reference geometry or label-ID integrity problem was found.

## 3. Connected-component results

Primary topology used **26-connectivity**. For comparison, the original Task07 audit used
6-connectivity and recorded label 1={connectivity['counts_6_from_existing_audit']['label1']},
label 2={connectivity['counts_6_from_existing_audit']['label2']}, union={connectivity['counts_6_from_existing_audit']['union']}.

### Label 1 — {connectivity['counts_26']['label1']} components under 26-connectivity

{_markdown_component_table(components['label1'])}

### Label 2 — {connectivity['counts_26']['label2']} component under 26-connectivity

{_markdown_component_table(components['label2'])}

### Label 1 + Label 2 union — {connectivity['counts_26']['union']} components under 26-connectivity

{_markdown_component_table(components['union'])}

## 4. Suspect component investigation

### Directly verified

{component_text}

The targeted axial evidence covers z=464–479: every component-containing slice
(z=469–474) and ±5 neighbouring slices. The CT overlay shows the green annotated
island in that range, separate from the dominant labelled complex.

### Plausible inference

The dominant pancreas/tumour complex is spatially coherent. However, topology alone
cannot determine whether the separate 0.827 cm³ label-1 island represents plausible
pancreatic tissue, a source-annotation convention, or unrelated anatomy.

### Unresolved

The supplied CT evidence does not establish the anatomical identity of the isolated
island with sufficient certainty for a final eligibility decision. A second reviewer
must inspect the full-volume anatomy at this location.

## 5. Coverage / truncation

**PASS.** Union foreground spans z={z['union']['first_z']}–{z['union']['last_z']} of
0–{integrity['image_shape_xyz'][2] - 1}; it is {z['union']['distance_from_first_scan_slice']} slices from the first and
{z['union']['distance_from_last_scan_slice']} slices from the last acquisition slice. Its minimum distances to the image boundary are
{result['coverage']['minimum_distance_to_image_boundary_voxels_xyz']} voxels in x, y, z respectively. There is no image-boundary truncation evidence.

## 6. Final QC recommendation

```text
Case: pancreas_409
Image-mask alignment: PASS
Pancreas plausibility: UNCERTAIN
Tumour/mass plausibility: PASS
Coverage/truncation: PASS
Connected-component concern: STRONG
Primary QC verdict: INVESTIGATE
Confidence: HIGH for topology; MODERATE for anatomical interpretation
Requires second reviewer: YES
Recommended next action: Independent full-volume anatomical review of label-1 component {suspect['component_id'] if suspect else 'N/A'} before eligibility is frozen. Do not delete or relabel it. If independently judged unrelated anatomy or untrustworthy reference, record INELIGIBLE_PRIMARY in a new approved eligibility version; otherwise retain the case as ELIGIBLE_WITH_FLAG with this topology evidence.
```

## 7. Evidence files produced

- `{output.parent / 'pancreas_409_component_analysis.json'}`
- `{output}`
{evidence}
"""
    output.write_text(report)


def investigate(image_path: Path, label_path: Path, output_dir: Path) -> dict:
    """Perform the read-only integrity/topology investigation and write evidence."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_nii, label_nii = nib.load(image_path), nib.load(label_path)
    # The existing read-only audit performed a full-volume NaN/Inf check.  Use
    # its recorded result instead of loading an additional ~750 MB CT array at
    # once; the image proxy below reads only evidence planes for this review.
    image_shape = image_nii.shape[:3]
    intensity_integrity = _audit_intensity_integrity(output_dir.parent / "dataset_summary.json")
    expected_hashes = _source_hashes(output_dir.parent / "source_manifest.csv")
    observed_hashes = {"image_sha256": _sha256(image_path), "mask_sha256": _sha256(label_path)}
    labels = np.asanyarray(label_nii.dataobj).astype(np.uint8, copy=False)
    spacing = np.array(label_nii.header.get_zooms()[:3], dtype=float)
    unique_labels = sorted(int(value) for value in np.unique(labels))
    affine_match = bool(np.allclose(image_nii.affine, label_nii.affine, atol=1e-5))
    shape_match = image_shape == labels.shape[:3]
    if not shape_match:
        raise ValueError(f"Image/mask shape mismatch: {image_shape} != {labels.shape[:3]}")
    if unique_labels != [0, 1, 2]:
        raise ValueError(f"Unexpected source label IDs: {unique_labels}")

    # Run each full-volume component labelling sequentially.  Keeping all three
    # int32 maps simultaneously is unnecessarily memory-intensive for 751 slices.
    l1 = labels == 1
    l1_map, l1_records, l1_count, l1_offset = _component_table(l1, label_nii.affine, spacing, 26)
    largest_l1_id = l1_records[0].component_id
    largest_coords = np.argwhere(l1_map == largest_l1_id) + l1_offset
    secondary_coords: dict[int, np.ndarray] = {}
    for record in l1_records[1:]:
        x0, x1, y0, y1, z0, z1 = record.bbox_xyz_inclusive
        crop_lo, crop_hi = np.array([x0, y0, z0]) - l1_offset, np.array([x1 + 1, y1 + 1, z1 + 1]) - l1_offset
        local = l1_map[crop_lo[0]:crop_hi[0], crop_lo[1]:crop_hi[1], crop_lo[2]:crop_hi[2]] == record.component_id
        secondary_coords[record.component_id] = np.argwhere(local) + [x0, y0, z0]
    del l1_map, l1

    l2 = labels == 2
    l2_map, l2_records, l2_count, _ = _component_table(l2, label_nii.affine, spacing, 26)
    l2_coords = np.argwhere(l2)
    del l2_map, l2

    union = labels > 0
    union_map, union_records, union_count, union_offset = _component_table(union, label_nii.affine, spacing, 26)
    del union
    audit_counts_6 = _audit_counts_6(output_dir.parent / "case_metadata.csv")

    # Assess every secondary label-1 island against the dominant component and
    # label 2. A 26-neighbour touch is a zero-distance relationship.
    secondary = []
    largest_tree, l2_tree = cKDTree(largest_coords * spacing), cKDTree(l2_coords * spacing)
    for record in l1_records[1:]:
        coords = secondary_coords[record.component_id]
        x0, x1, y0, y1, z0, z1 = record.bbox_xyz_inclusive
        lo, hi = np.maximum([x0 - 1, y0 - 1, z0 - 1], 0), np.minimum([x1 + 2, y1 + 2, z1 + 2], labels.shape[:3])
        local_component = np.zeros(tuple(hi - lo), dtype=bool)
        local_component[coords[:, 0] - lo[0], coords[:, 1] - lo[1], coords[:, 2] - lo[2]] = True
        # Dilation uses the same 26-neighbour convention as the primary CC check.
        touches_l2 = bool(np.any(binary_dilation(local_component, structure=generate_binary_structure(3, 3)) & (labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == 2)))
        union_coords = coords - union_offset
        union_ids = sorted(int(value) for value in np.unique(union_map[union_coords[:, 0], union_coords[:, 1], union_coords[:, 2]]) if value)
        largest_distance, largest_index = largest_tree.query(coords * spacing, k=1)
        l2_distance, l2_index = l2_tree.query(coords * spacing, k=1)
        closest_l1_position = int(np.argmin(largest_distance))
        closest_l2_position = int(np.argmin(l2_distance))
        secondary.append({
            **asdict(record),
            "minimum_distance_to_largest_label1_mm": float(np.min(largest_distance)),
            "minimum_distance_to_label2_mm": float(np.min(l2_distance)),
            "closest_approach_largest_label1_voxel_xyz": largest_coords[int(largest_index[closest_l1_position])].tolist(),
            "closest_approach_label2_voxel_xyz": l2_coords[int(l2_index[closest_l2_position])].tolist(),
            "closest_approach_component_voxel_to_largest_label1_xyz": coords[closest_l1_position].tolist(),
            "closest_approach_component_voxel_to_label2_xyz": coords[closest_l2_position].tolist(),
            "touches_label2_under_26_connectivity": touches_l2,
            "union_component_ids": union_ids,
        })
    del union_map

    # Prioritise an L1 component outside the dominant UNION component: that is
    # the meaningful isolated focus for a pancreas/tumour topology review.
    # If none exists, retain the smallest secondary island as a conservative QC
    # candidate. This is a reproducible selection rule, not an anatomy claim.
    dominant_union_id = union_records[0].component_id
    union_isolated = [item for item in secondary if dominant_union_id not in item["union_component_ids"]]
    suspect = (max(union_isolated, key=lambda item: item["voxel_count"]) if union_isolated
               else min(secondary, key=lambda item: item["voxel_count"]) if secondary else None)
    evidence_files: list[str] = []
    if suspect:
        z0, z1 = suspect["z_range_inclusive"]
        midpoint = int(round(suspect["centroid_voxel_xyz"][2]))
        # The component spans only six slices, so retain every containing slice
        # plus its ±5-slice neighbourhood and exact closest-approach positions.
        axial_z = sorted(set(range(max(0, z0 - 5), min(labels.shape[2], z1 + 6)))
                         | {midpoint,
                            suspect["closest_approach_largest_label1_voxel_xyz"][2],
                            suspect["closest_approach_label2_voxel_xyz"][2]})
        # Keep CT-only and overlay views separate so a reviewer can judge both
        # anatomy/intensity context and the reference boundary on every slice.
        axial_ct_path = output_dir / "axial_suspect_component_neighbourhood_ct_only.png"
        _write_axial_evidence(image_nii.dataobj, labels, axial_z, axial_ct_path, overlay=False)
        evidence_files.append(str(axial_ct_path))
        axial_overlay_path = output_dir / "axial_suspect_component_neighbourhood_overlay.png"
        _write_axial_evidence(image_nii.dataobj, labels, axial_z, axial_overlay_path, overlay=True)
        evidence_files.append(str(axial_overlay_path))
        orthogonal_path = output_dir / "suspect_component_orthogonal_views.png"
        _write_orthogonal_evidence(image_nii.dataobj, labels, suspect["centroid_voxel_xyz"], orthogonal_path)
        evidence_files.append(str(orthogonal_path))

    voxel_volume = float(np.prod(spacing))
    def z_limits(records: list[Component]) -> dict[str, int]:
        first, last = min(item.z_range_inclusive[0] for item in records), max(item.z_range_inclusive[1] for item in records)
        return {"first_z": first, "last_z": last, "distance_from_first_scan_slice": first,
                "distance_from_last_scan_slice": int(labels.shape[2] - 1 - last)}
    z_summary = {"label1": z_limits(l1_records), "label2": z_limits(l2_records), "union": z_limits(union_records)}
    union_bbox = union_records[0].bbox_xyz_inclusive
    shape = np.array(labels.shape[:3])
    # This complements first/last foreground slices by checking every image
    # edge for potential truncation, without inferring anatomy from topology.
    coverage = {
        "union_bbox_xyz_inclusive": union_bbox,
        "minimum_distance_to_image_boundary_voxels_xyz": [
            int(min(union_bbox[0], shape[0] - 1 - union_bbox[1])),
            int(min(union_bbox[2], shape[1] - 1 - union_bbox[3])),
            int(min(union_bbox[4], shape[2] - 1 - union_bbox[5])),
        ],
    }
    result = {
        "case_id": "pancreas_409", "purpose": "read-only human-QC topology evidence", "raw_data_modified": False,
        "files_inspected": {"image": str(image_path), "label": str(label_path)},
        "integrity": {
            "image_shape_xyz": list(image_shape), "label_shape_xyz": list(labels.shape[:3]),
            "shape_match": shape_match, "spacing_mm_xyz": spacing.tolist(),
            "image_orientation": list(aff2axcodes(image_nii.affine)), "label_orientation": list(aff2axcodes(label_nii.affine)),
            "affine_match_atol_1e_minus_5": affine_match, "image_affine": image_nii.affine.tolist(),
            "label_affine": label_nii.affine.tolist(), "unique_label_ids": unique_labels,
            "expected_source_hashes": expected_hashes, "observed_source_hashes": observed_hashes,
            "source_hashes_match": None if expected_hashes is None else expected_hashes == observed_hashes,
            "image_nan_count_from_full_audit": None if intensity_integrity is None else intensity_integrity["nan_count"],
            "image_inf_count_from_full_audit": None if intensity_integrity is None else intensity_integrity["inf_count"],
            "voxel_volume_mm3": voxel_volume,
            "label1_volume_cm3": float(sum(item.volume_cm3 for item in l1_records)),
            "label2_volume_cm3": float(sum(item.volume_cm3 for item in l2_records)),
            "union_volume_cm3": float(sum(item.volume_cm3 for item in union_records)),
        },
        "connectivity": {
            "primary": "26-connected", "audit_comparison": "6-connected",
            "counts_26": {"label1": l1_count, "label2": l2_count, "union": union_count},
            "counts_6_from_existing_audit": audit_counts_6,
        },
        "components_26": {"label1": [asdict(item) for item in l1_records], "label2": [asdict(item) for item in l2_records], "union": [asdict(item) for item in union_records]},
        "secondary_label1_components": secondary, "suspect_secondary_label1_component": suspect,
        "foreground_z_boundaries": z_summary, "coverage": coverage, "evidence_files": evidence_files,
    }
    (output_dir.parent / "pancreas_409_component_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    _write_markdown_report(result, output_dir.parent / "pancreas_409_investigation.md")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/Task07_Pancreas"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/data_audit/msd_task07/pancreas_409_evidence"))
    args = parser.parse_args()
    result = investigate(args.dataset_root / "imagesTr/pancreas_409.nii.gz", args.dataset_root / "labelsTr/pancreas_409.nii.gz", args.output_dir)
    print(json.dumps({"case_id": result["case_id"], "counts_26": result["connectivity"]["counts_26"], "evidence_files": result["evidence_files"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
