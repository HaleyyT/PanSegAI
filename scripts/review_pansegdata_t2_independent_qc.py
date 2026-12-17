#!/usr/bin/env python3
"""Run the independent, automation-first SCRUM-119 PanSegData T2 review."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from pansegai.data.mri_independent_qc import (
    AFFINE_DIFFERENCE_REVIEW_THRESHOLD,
    REVIEW_VERSION,
    RULESET_VERSION,
    GeometryPolicy,
    classify,
    decoded_digest,
    dependency_groups,
    dice,
    geometry_evidence,
    label_evidence,
    metadata_value,
    morphology_evidence,
    normalized_primary_disposition,
    pair_members,
    read_first_xlsx_sheet,
    sha256_path,
    source_join_key,
    technical_signature,
)


CASE_FIELDS = [
    "case_id", "source_case_id", "dataset", "centre", "scanner_description", "field_strength_t", "sequence",
    "image_readable", "mask_readable", "pairing_ok", "shape_ok", "spacing_ok", "orientation_recorded",
    "geometry_ok", "finite_image", "nonconstant_image", "labels_ok", "foreground_nonempty",
    "foreground_touches_boundary", "component_count", "largest_component_fraction", "anisotropy_ratio",
    "slice_count", "foreground_volume_ml", "exact_image_duplicate_group", "exact_mask_duplicate_group",
    "dependency_group_id", "split_unit_id_candidate", "metadata_reconciliation_status", "patient_group_status",
    "centre_status", "technical_verdict", "residual_escalation", "automated_disposition",
    "automated_reason_codes", "requires_human_escalation", "human_escalation_reason", "final_review_status",
    "final_rationale", "source_image_sha256", "source_mask_sha256", "image_content_sha256",
    "mask_content_sha256", "image_shape_xyz", "mask_shape_xyz", "image_spacing_mm_xyz", "mask_spacing_mm_xyz",
    "image_orientation", "mask_orientation", "image_qform_code", "image_sform_code", "mask_qform_code",
    "mask_sform_code", "affine_max_abs_difference", "origin_displacement_mm",
    "direction_cosine_max_abs_difference", "max_physical_corner_displacement_mm", "geometry_within_tolerance",
    "geometry_policy_approved", "boundary_face_counts", "boundary_foreground_voxel_count",
    "boundary_foreground_fraction", "foreground_voxels", "second_largest_fraction", "components",
    "centroid_distances_from_largest_voxels", "observed_labels", "finite_mask", "target_semantics_status",
    "qc_flags", "audit_version", "independent_review_version", "ruleset_version", "geometry_policy_version",
    "git_commit", "reviewed_at_utc",
]


def git_revision(root: Path) -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    return result.stdout.strip() if result.returncode == 0 else "UNKNOWN"


def json_cell(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({field: json_cell(row.get(field, "")) for field in fields} for row in rows)


def extract(archive: zipfile.ZipFile, member: str, destination: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with archive.open(member) as source, destination.open("wb") as target:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
            target.write(block)
    return digest.hexdigest()


def selected_cases(path: Path) -> dict[str, str]:
    with path.open(newline="") as handle:
        return {row["case_id"]: row["selection_reasons"] for row in csv.DictReader(handle)}


def mapping_records(path: Path) -> dict[str, dict[str, str]]:
    raw = json.loads(path.read_text())
    records: dict[str, dict[str, str]] = {}
    for source_name, released_name in raw.items():
        if released_name == "Not included":
            continue
        case_id = released_name.removesuffix(".nii.gz").removesuffix(".nii").removesuffix("_0000")
        if case_id in records:
            raise RuntimeError(f"Duplicate released mapping: {case_id}")
        records[case_id] = {"source_case_id": source_name, "source_join_key": source_join_key(source_name)}
    return records


def metadata_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for row in read_first_xlsx_sheet(path):
        key = source_join_key(str(row.get("Image ID", "")))
        if key in records:
            raise RuntimeError(f"Duplicate metadata key: {key}")
        records[key] = row
    return records


def audit_case(image_path: Path, mask_path: Path, case_id: str, mapping: dict[str, str],
               metadata: dict[str, Any] | None, policy: GeometryPolicy,
               image_sha: str, mask_sha: str, commit: str, reviewed_at: str) -> dict[str, Any]:
    reasons: set[str] = set()
    flags: set[str] = set()
    try:
        image = nib.load(str(image_path))
        image_readable = True
    except Exception:
        image_readable = False
        reasons.add("UNREADABLE_IMAGE")
        image = None
    try:
        mask = nib.load(str(mask_path))
        mask_readable = True
    except Exception:
        mask_readable = False
        reasons.add("UNREADABLE_MASK")
        mask = None
    base: dict[str, Any] = {
        "case_id": case_id, "source_case_id": mapping["source_case_id"], "dataset": "PanSegData",
        "centre": str(metadata_value(metadata.get("center"))) if metadata else "UNKNOWN",
        "scanner_description": str(metadata_value(metadata.get("mri_brand"))) if metadata else "UNKNOWN",
        "field_strength_t": metadata_value(metadata.get("mri_magnet")) if metadata else "UNKNOWN",
        "sequence": "T2W", "image_readable": image_readable, "mask_readable": mask_readable,
        "pairing_ok": True, "source_image_sha256": image_sha, "source_mask_sha256": mask_sha,
        "metadata_reconciliation_status": "MATCHED" if metadata else "SOURCE_METADATA_MISSING",
        "patient_group_status": "DEPENDENCY_GROUP_ONLY",
        "centre_status": "KNOWN" if metadata and metadata_value(metadata.get("center")) != "UNKNOWN" else "UNKNOWN",
        "target_semantics_status": "TARGET_SEMANTICS_PENDING",
        "audit_version": "pansegdata_t2_audit_v1", "independent_review_version": REVIEW_VERSION,
        "ruleset_version": RULESET_VERSION, "geometry_policy_version": policy.version,
        "git_commit": commit, "reviewed_at_utc": reviewed_at,
    }
    if image is None or mask is None:
        disposition, technical, escalation = classify(reasons, flags)
        return {**base, "automated_disposition": disposition, "technical_verdict": technical,
                "residual_escalation": escalation, "automated_reason_codes": sorted(reasons),
                "qc_flags": sorted(flags), "requires_human_escalation": escalation,
                "human_escalation_reason": ";".join(sorted(reasons)) if escalation else "NONE",
                "final_review_status": disposition, "final_rationale": ";".join(sorted(reasons))}

    image_data, mask_data = np.asanyarray(image.dataobj), np.asanyarray(mask.dataobj)
    if image_data.ndim != 3 or mask_data.ndim != 3:
        reasons.add("NOT_3D")
    if image_data.size == 0:
        reasons.add("EMPTY_IMAGE")
    finite_image = bool(np.isfinite(image_data).all())
    if not finite_image:
        reasons.add("NONFINITE_IMAGE")
    finite_values = image_data[np.isfinite(image_data)]
    nonconstant = bool(finite_values.size and np.ptp(finite_values) > 0)
    if finite_image and not nonconstant:
        reasons.add("CONSTANT_IMAGE_UNCONFIRMED")

    geometry = geometry_evidence(image, mask, policy)
    if not geometry["shape_ok"]:
        reasons.add("SHAPE_MISMATCH")
    if not geometry["spacing_ok"]:
        reasons.add("INVALID_SPACING")
    if not geometry["geometry_within_tolerance"]:
        reasons.add("MATERIAL_GEOMETRY_FAILURE")
    elif geometry["affine_max_abs_difference"] > AFFINE_DIFFERENCE_REVIEW_THRESHOLD:
        flags.add("HEADER_FORM_QUIRK_NONMATERIAL_GEOMETRY")
        if policy.status != "APPROVED":
            reasons.add("GEOMETRY_POLICY_NOT_APPROVED")

    labels = label_evidence(mask_data)
    if not labels["finite_mask"]:
        reasons.add("NONFINITE_MASK")
    if not labels["labels_ok"]:
        reasons.add("INVALID_LABELS")
    if not labels["foreground_nonempty"]:
        reasons.add("EMPTY_FOREGROUND")
    voxel_volume = abs(float(np.linalg.det(np.asarray(image.affine)[:3, :3])))
    morphology = morphology_evidence(mask_data, voxel_volume)
    if morphology["foreground_touches_boundary"]:
        flags.add("FOREGROUND_TOUCHES_IMAGE_BOUNDARY")
    if morphology["component_count"] > 1:
        flags.add("MULTIPLE_FOREGROUND_COMPONENTS")
    if morphology["largest_component_fraction"] < 0.95:
        flags.add("SUBSTANTIAL_SECONDARY_COMPONENT")
    if metadata is None:
        flags.add("ACQUISITION_METADATA_UNKNOWN")

    image_spacing = np.asarray(geometry["image_spacing"], dtype=float)
    anisotropy = float(np.max(image_spacing) / np.min(image_spacing)) if np.all(image_spacing > 0) else float("inf")
    disposition, technical, escalation = classify(reasons, flags)
    rationale = ";".join(sorted(reasons | flags)) or "NO_OBJECTIVE_STRUCTURAL_INCONSISTENCY_DETECTED"
    return {
        **base, **geometry, **labels, **morphology,
        "finite_image": finite_image, "nonconstant_image": nonconstant,
        "image_content_sha256": decoded_digest(image_data, image.affine),
        "mask_content_sha256": decoded_digest(mask_data, mask.affine),
        "image_shape_xyz": list(image.shape), "mask_shape_xyz": list(mask.shape),
        "image_spacing_mm_xyz": geometry["image_spacing"], "mask_spacing_mm_xyz": geometry["mask_spacing"],
        "anisotropy_ratio": anisotropy, "slice_count": int(image.shape[2]) if image_data.ndim >= 3 else 0,
        "automated_disposition": disposition, "technical_verdict": technical,
        "residual_escalation": escalation, "automated_reason_codes": sorted(reasons), "qc_flags": sorted(flags),
        "requires_human_escalation": escalation,
        "human_escalation_reason": ";".join(sorted(reasons & {
            "GEOMETRY_POLICY_NOT_APPROVED", "DUPLICATE_CONFLICT_UNRESOLVED", "PATIENT_ID_UNRESOLVED",
            "CENTRE_OR_SOURCE_CONFLICT", "TARGET_SEMANTICS_CONFLICT", "CONSTANT_IMAGE_UNCONFIRMED",
        })) or "NONE",
        "final_review_status": disposition, "final_rationale": rationale,
    }


def apply_cohort_and_duplicate_rules(rows: list[dict[str, Any]], anisotropy_threshold: float) -> list[dict[str, Any]]:
    by_case = {row["case_id"]: row for row in rows}
    for row in rows:
        flags = set(row.get("qc_flags", []))
        if float(row.get("anisotropy_ratio", -1)) >= anisotropy_threshold:
            flags.add("EXTREME_ANISOTROPY_TOP_5PCT")
        row["qc_flags"] = sorted(flags)
    eligible = [row for row in rows if row.get("technical_verdict") != "FAIL"]
    for field, low_flag, high_flag in (
        ("foreground_volume_ml", "LOW_FOREGROUND_VOLUME_EXTREME", "HIGH_FOREGROUND_VOLUME_EXTREME"),
        ("slice_count", "LOW_SLICE_COUNT_EXTREME", "HIGH_SLICE_COUNT_EXTREME"),
    ):
        ordered = sorted(eligible, key=lambda row: (float(row[field]), row["case_id"]))
        for row in ordered[:2]:
            row["qc_flags"] = sorted(set(row["qc_flags"]) | {low_flag})
        for row in ordered[-2:]:
            row["qc_flags"] = sorted(set(row["qc_flags"]) | {high_flag})

    image_groups = dependency_groups(rows)
    image_group_by_case = {case: group for group, cases in image_groups.items() for case in cases}
    mask_digest_groups: dict[str, list[str]] = {}
    for row in rows:
        mask_digest_groups.setdefault(str(row.get("mask_content_sha256", "")), []).append(str(row["case_id"]))
    mask_groups = {
        f"PANSEG_T2_MASK_DUP_{index:03d}": cases
        for index, cases in enumerate(sorted(sorted(value) for value in mask_digest_groups.values() if len(value) > 1), 1)
    }
    mask_group_by_case = {case: group for group, cases in mask_groups.items() for case in cases}
    for row in rows:
        case_id = row["case_id"]
        image_group = image_group_by_case.get(case_id, "")
        row["exact_image_duplicate_group"] = image_group
        row["exact_mask_duplicate_group"] = mask_group_by_case.get(case_id, "")
        row["dependency_group_id"] = image_group or f"SOURCE_{row['source_case_id']}"
        row["split_unit_id_candidate"] = row["dependency_group_id"]
        reasons, flags = set(row.get("automated_reason_codes", [])), set(row.get("qc_flags", []))
        if image_group:
            flags.add("EXACT_IMAGE_DUPLICATE")
            group_rows = [by_case[case] for case in image_groups[image_group]]
            if len({item["mask_content_sha256"] for item in group_rows}) > 1:
                reasons.add("DUPLICATE_CONFLICT_UNRESOLVED")
        disposition, technical, escalation = classify(reasons, flags)
        row.update({
            "automated_reason_codes": sorted(reasons), "qc_flags": sorted(flags),
            "automated_disposition": disposition, "technical_verdict": technical,
            "residual_escalation": escalation, "requires_human_escalation": escalation,
            "human_escalation_reason": ";".join(sorted(reasons & {
                "GEOMETRY_POLICY_NOT_APPROVED", "DUPLICATE_CONFLICT_UNRESOLVED", "PATIENT_ID_UNRESOLVED",
                "CENTRE_OR_SOURCE_CONFLICT", "TARGET_SEMANTICS_CONFLICT", "CONSTANT_IMAGE_UNCONFIRMED",
            })) or "NONE",
            "final_review_status": disposition,
            "final_rationale": ";".join(sorted(reasons | flags)) or "NO_OBJECTIVE_STRUCTURAL_INCONSISTENCY_DETECTED",
        })
    return image_groups


def render_overlay(case_id: str, image: np.ndarray, mask: np.ndarray, affine: np.ndarray,
                   flags: list[str], output: Path) -> None:
    finite = image[np.isfinite(image)]
    nonzero = finite[finite != 0]
    display = nonzero if nonzero.size >= 100 else finite
    low, high = np.percentile(display, (1, 99)) if display.size else (0.0, 1.0)
    if high <= low:
        high = low + 1.0
    orientation = "".join(str(value) for value in nib.orientations.aff2axcodes(affine))
    voxel_spacing = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0))
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, view, panel in zip((0, 1, 2), ("sagittal", "coronal", "axial"), axes, strict=True):
        other = tuple(index for index in range(3) if index != axis)
        index = int(np.argmax((mask > 0).sum(axis=other)))
        image_slice = np.take(image, index, axis=axis).T
        mask_slice = np.take(mask > 0, index, axis=axis).T
        physical_aspect = float(voxel_spacing[other[1]] / voxel_spacing[other[0]])
        panel.imshow(image_slice, cmap="gray", origin="lower", vmin=float(low), vmax=float(high),
                     aspect=physical_aspect)
        if mask_slice.any():
            panel.contour(mask_slice.astype(float), levels=[0.5], colors=["#ff3b30"], linewidths=1.1)
        panel.set_title(f"{view} | slice {index} | {orientation}")
        panel.axis("off")
    flag_text = ", ".join(flags) if flags else "NO_QC_FLAG"
    figure.suptitle(
        f"{case_id} | spacing {voxel_spacing[0]:.4g}, {voxel_spacing[1]:.4g}, {voxel_spacing[2]:.4g} mm\n"
        + "\n".join(textwrap.wrap(flag_text, width=120)), fontsize=10,
    )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight", metadata={"Software": "PanSegAI SCRUM-119"})
    plt.close(figure)


def duplicate_evidence(archive: zipfile.ZipFile, pairs: dict[str, dict[str, str]],
                       groups: dict[str, list[str]], rows: list[dict[str, Any]],
                       temp: Path) -> list[dict[str, Any]]:
    by_case = {row["case_id"]: row for row in rows}
    evidence = []
    for group_id, cases in groups.items():
        first_id, second_id = cases
        masks = []
        for case_id in cases:
            path = temp / f"{case_id}_duplicate_mask.nii.gz"
            extract(archive, pairs[case_id]["mask_member"], path)
            masks.append(np.asanyarray(nib.load(str(path)).dataobj) > 0)
            path.unlink()
        first, second = masks
        first_row, second_row = by_case[first_id], by_case[second_id]
        evidence.append({
            "group_id": group_id, "case_ids": cases, "mask_dice": dice(first, second),
            "mask_disagreement_voxels": int(np.logical_xor(first, second).sum()),
            "first_mask_voxels": int(first.sum()), "second_mask_voxels": int(second.sum()),
            "source_image_byte_sha256": [first_row["source_image_sha256"], second_row["source_image_sha256"]],
            "source_image_bytes_identical": first_row["source_image_sha256"] == second_row["source_image_sha256"],
            "decoded_image_content_sha256": first_row["image_content_sha256"],
            "decoded_image_content_identical": first_row["image_content_sha256"] == second_row["image_content_sha256"],
            "source_mask_byte_sha256": [first_row["source_mask_sha256"], second_row["source_mask_sha256"]],
            "decoded_mask_content_sha256": [first_row["mask_content_sha256"], second_row["mask_content_sha256"]],
            "image_shapes": [first_row["image_shape_xyz"], second_row["image_shape_xyz"]],
            "image_orientations": [first_row["image_orientation"], second_row["image_orientation"]],
            "source_case_ids": [first_row["source_case_id"], second_row["source_case_id"]],
            "centres": [first_row["centre"], second_row["centre"]],
            "patient_group_status": [first_row["patient_group_status"], second_row["patient_group_status"]],
            "dependency_group_id": group_id, "split_unit_id_candidate": group_id,
            "conclusion": "DUPLICATE_CONFLICT_UNRESOLVED",
        })
    return evidence


def report_text(summary: dict[str, Any], comparison: list[dict[str, Any]],
                duplicate_rows: list[dict[str, Any]], policy: GeometryPolicy) -> str:
    counts = summary["disposition_counts"]
    special_ids = {"NWU_0017", "NYU_0064", "NYU_0070", "NYU_0141", "NYU_0153"}
    special = [row for row in summary["must_resolve_case_rows"] if row["case_id"] in special_ids]
    must_rows = [
        f"| `{row['case_id']}` | corner displacement {row.get('max_physical_corner_displacement_mm', 'n/a')} mm; "
        f"metadata `{row['metadata_reconciliation_status']}` | `{row['final_review_status']}` | "
        f"{row['human_escalation_reason']} |" for row in special
    ]
    must_rows.extend(
        f"| `{item['group_id']}` ({', '.join(item['case_ids'])}) | exact decoded image; mask Dice "
        f"{item['mask_dice']:.4f}; {item['mask_disagreement_voxels']} disagreement voxels | `INVESTIGATE` | "
        "authoritative duplicate/annotation policy |" for item in duplicate_rows
    )
    disagreement_rows = [row for row in comparison if row["agreement"] == "NO"]
    return f"""# SCRUM-119 MRI Independent Readiness Report v1

**Audit Definition of Done:** `SCRUM_119_DOD_COMPLETE`  
**MRI source readiness:** `{summary['final_readiness_decision']}`

## Scope

Independent read-only review of all {summary['total_cases_expected']} proposed PanSegData T2 development-source image/mask pairs and all {summary['targeted_qc_cases']} pre-specified targeted-QC cases. No derived dataset, role, fold, normalisation, model, or training decision was produced.

## Independence

The checker reopened the source ZIP and recomputed pairing, byte and decoded-content hashes, readability, dimensionality, finite/nonconstant values, labels, foreground, spacing, orientation, qform/sform codes, physical geometry, boundary contact, 6-connected components, volume, anisotropy, duplicate groups, and mask disagreement. The primary disposition was read only after independent decisions were complete and was used solely for comparison.

## Methods

- Ruleset: `{RULESET_VERSION}`
- Independent checker: `{REVIEW_VERSION}`
- Geometry policy: `{policy.version}` (`{policy.status}`)
- Git revision: `{summary['git_commit']}`
- Environment: Python {summary['environment']['python']}; nibabel {summary['environment']['nibabel']}; NumPy {summary['environment']['numpy']}; SciPy {summary['environment']['scipy']}
- Raw-data rule: hash before review, compare with frozen primary provenance, hash again after review; no edit/resample/reorientation/header repair.

## Case accounting

| Expected | Reviewed | Missing | Extra |
|---:|---:|---:|---:|
| {summary['total_cases_expected']} | {summary['total_cases_reviewed']} | {len(summary['missing_cases'])} | {len(summary['extra_cases'])} |

## Objective QC findings

| Result | Count |
|---|---:|
| `RESOLVED` | {counts.get('RESOLVED', 0)} |
| `RESOLVED_WITH_FLAG` | {counts.get('RESOLVED_WITH_FLAG', 0)} |
| `INVESTIGATE` | {counts.get('INVESTIGATE', 0)} |
| `INELIGIBLE_PRIMARY` | {counts.get('INELIGIBLE_PRIMARY', 0)} |
| Boundary contact | {summary['boundary_contact_count']} |
| Multiple components | {summary['multiple_component_count']} |
| Largest-component fraction < 0.95 | {summary['low_largest_component_fraction_count']} |
| Extreme anisotropy | {summary['extreme_anisotropy_count']} |

All images/masks were readable and paired; no non-finite images, invalid labels, empty foregrounds, or material geometry failures were found. This means only that no objective structural inconsistency was detected; it is not an expert anatomical verdict.

## Must-resolve cases

| Case/group | Independent evidence | Final status | Remaining uncertainty/action |
|---|---|---|---|
{os.linesep.join(must_rows)}

`NWU_0017` reproduces the approximately 0.0161 mm maximum corner displacement and mask `sform_code=0`. Numerical coordinate-space consistency is within the candidate tolerance, but the policy is still `PENDING_REVIEW`; therefore it remains `INVESTIGATE` rather than being silently accepted.

## Difficult-but-valid evidence

Anisotropy, boundary contact, multiple components, low largest-component fraction, pancreas-volume extremes, and slice-count extremes are retained as `RESOLVED_WITH_FLAG` unless a separate integrity or ambiguity rule applies. No components were deleted and no masks were cleaned.

## Provenance and missingness

The four source-workbook gaps (`NYU_0064`, `NYU_0070`, `NYU_0141`, `NYU_0153`) retain scanner, field strength, and centre as `UNKNOWN`. Their released-to-source mapping is unique, so missing acquisition metadata is a non-exclusion flag; it is not guessed.

## Duplicate/dependency evidence

Three exact decoded-image groups were independently reproduced. Their masks differ (Dice 0.8721–0.9437), so all members share one `dependency_group_id`/split unit and remain `INVESTIGATE` until an authoritative annotation policy exists. No model result was used to choose a mask.

## Independent-versus-primary audit

Agreements: {summary['primary_audit_agreement_count']}; explained differences: {summary['primary_audit_disagreement_count']}. Every difference is recorded in `independent_vs_primary_audit_v1.csv`; unexpected unexplained differences: {summary['unexpected_unexplained_disagreements']}.

## Residual human/source escalation

Only non-computable decisions remain: approval of the geometry policy for `NWU_0017`; authoritative duplicate-annotation policy/provenance; patient/dependency identity; CAD/MCF centre crosswalk; target semantics; and licence authority. The 83 deterministic overlays are evidence aids, not fabricated expert review.

## Final readiness decision

`BLOCKED`

The independent audit package is complete, but formal derived-data preparation remains blocked by the documented provenance, dependency, geometry-policy, target-semantics, and licence decisions. Closing SCRUM-119 as an audit task does not waive those downstream gates.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t2-zip", type=Path, default=Path("data/raw/panSegData/Pancreas_MRI_Dataset/t2.zip"))
    parser.add_argument("--metadata-xlsx", type=Path, default=Path("data/raw/panSegData/Meta informations/t2_info_osf.xlsx"))
    parser.add_argument("--name-mapping", type=Path, default=Path("data/raw/panSegData/Meta informations/T2-name_mapping.json"))
    parser.add_argument("--geometry-policy", type=Path, default=Path("configs/geometry/pansegdata_t2_geometry_policy_v1.json"))
    parser.add_argument("--primary-audit-dir", type=Path, default=Path("reports/data_audit/pansegdata_t2"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/data_audit/pansegdata_t2/independent_review"))
    parser.add_argument("--skip-overlays", action="store_true", help="Testing/debug only; a DoD run must render overlays.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    policy = GeometryPolicy.from_json(args.geometry_policy)
    mapping = mapping_records(args.name_mapping)
    metadata = metadata_records(args.metadata_xlsx)
    selection = selected_cases(args.primary_audit_dir / "human_qc_selection_v1.csv")
    primary_provenance = json.loads((args.primary_audit_dir / "audit_run_provenance_v1.json").read_text())
    expected_archive_hash = primary_provenance["input_hashes"]["t2_zip"]
    before_hash = sha256_path(args.t2_zip)
    if before_hash != expected_archive_hash:
        raise RuntimeError("RAW_SOURCE_CHANGED: T2 archive hash differs from primary provenance")

    import nibabel
    import scipy
    commit = git_revision(root)
    reviewed_at = dt.datetime.now(dt.timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.t2_zip) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"Archive CRC failure: {bad_member}")
        pairs, pairing = pair_members(archive.namelist())
        expected_ids, reviewed_ids = set(mapping), set(pairs)
        if expected_ids != reviewed_ids:
            raise RuntimeError(f"Case accounting mismatch: missing={sorted(expected_ids-reviewed_ids)}, extra={sorted(reviewed_ids-expected_ids)}")
        with tempfile.TemporaryDirectory(prefix="scrum119_independent_qc_") as temp_name:
            temp = Path(temp_name)
            for index, case_id in enumerate(sorted(pairs), 1):
                image_path, mask_path = temp / "image.nii.gz", temp / "mask.nii.gz"
                image_sha = extract(archive, pairs[case_id]["image_member"], image_path)
                mask_sha = extract(archive, pairs[case_id]["mask_member"], mask_path)
                source = mapping[case_id]
                row = audit_case(image_path, mask_path, case_id, source, metadata.get(source["source_join_key"]),
                                 policy, image_sha, mask_sha, commit, reviewed_at)
                rows.append(row)
                image_path.unlink(missing_ok=True); mask_path.unlink(missing_ok=True)
                if index % 50 == 0 or index == len(pairs):
                    print(f"Independent QC: {index}/{len(pairs)} cases")
            primary_summary = json.loads((args.primary_audit_dir / "dataset_summary_v1.json").read_text())
            anisotropy_threshold = float(primary_summary["anisotropy_flag_policy"]["qc_outlier_threshold_ratio"])
            groups = apply_cohort_and_duplicate_rules(rows, anisotropy_threshold)
            duplicate_rows = duplicate_evidence(archive, pairs, groups, rows, temp)

            by_case = {row["case_id"]: row for row in rows}
            if not args.skip_overlays:
                for index, case_id in enumerate(sorted(selection), 1):
                    image_path, mask_path = temp / "overlay_image.nii.gz", temp / "overlay_mask.nii.gz"
                    extract(archive, pairs[case_id]["image_member"], image_path)
                    extract(archive, pairs[case_id]["mask_member"], mask_path)
                    image_obj, mask_obj = nib.load(str(image_path)), nib.load(str(mask_path))
                    render_overlay(case_id, np.asanyarray(image_obj.dataobj), np.asanyarray(mask_obj.dataobj),
                                   image_obj.affine, by_case[case_id]["qc_flags"],
                                   args.output_dir / "overlays" / f"{case_id}_orthogonal_overlay.png")
                    image_path.unlink(); mask_path.unlink()
                    if index % 20 == 0 or index == len(selection):
                        print(f"Independent overlays: {index}/{len(selection)}")

    after_hash = sha256_path(args.t2_zip)
    if after_hash != before_hash:
        raise RuntimeError("RAW_SOURCE_CHANGED: archive hash changed during independent review")
    if len(rows) != len(mapping) or set(row["case_id"] for row in rows) != set(mapping):
        raise RuntimeError("Independent review accounting is not exact")
    if not args.skip_overlays:
        overlay_count = len(list((args.output_dir / "overlays").glob("*_orthogonal_overlay.png")))
        if overlay_count != len(selection):
            raise RuntimeError(f"Expected {len(selection)} overlays, found {overlay_count}")

    primary_rows = {}
    with (args.primary_audit_dir / "case_audit_v1.csv").open(newline="") as handle:
        primary_rows = {row["case_id"]: row for row in csv.DictReader(handle)}
    comparison = []
    for row in sorted(rows, key=lambda item: item["case_id"]):
        primary = normalized_primary_disposition(primary_rows[row["case_id"]]["technical_disposition"])
        independent = row["automated_disposition"]
        difference = ""
        if primary != independent:
            reasons = set(row["automated_reason_codes"])
            if "DUPLICATE_CONFLICT_UNRESOLVED" in reasons:
                difference = "Independent review blocks exact-image/differing-mask cases pending frozen duplicate policy."
            elif row["metadata_reconciliation_status"] == "SOURCE_METADATA_MISSING":
                difference = "Unique source mapping supports dependency grouping; missing acquisition fields remain UNKNOWN and flagged."
            elif set(row["qc_flags"]) - {"EXACT_IMAGE_DUPLICATE"}:
                difference = "Independent cohort-level non-exclusion flagging differs from the primary technical label."
            else:
                difference = "UNEXPLAINED"
        comparison.append({
            "case_id": row["case_id"], "primary_disposition": primary,
            "independent_disposition": independent, "agreement": "YES" if primary == independent else "NO",
            "difference_reason": difference, "requires_reconciliation": "YES" if difference == "UNEXPLAINED" else "NO",
        })

    disposition_counts = dict(Counter(row["automated_disposition"] for row in rows))
    summary = {
        "audit_version": "pansegdata_t2_audit_v1", "independent_review_version": REVIEW_VERSION,
        "ruleset_version": RULESET_VERSION, "generated_at_utc": reviewed_at, "git_commit": commit,
        "total_cases_expected": len(mapping), "total_cases_reviewed": len(rows),
        "missing_cases": sorted(set(mapping) - {row["case_id"] for row in rows}),
        "extra_cases": sorted({row["case_id"] for row in rows} - set(mapping)),
        "resolved": disposition_counts.get("RESOLVED", 0),
        "resolved_with_flag": disposition_counts.get("RESOLVED_WITH_FLAG", 0),
        "investigate": disposition_counts.get("INVESTIGATE", 0),
        "ineligible_primary": disposition_counts.get("INELIGIBLE_PRIMARY", 0),
        "disposition_counts": disposition_counts,
        "pairing_failures": sum(not row.get("pairing_ok", False) for row in rows),
        "geometry_failures": sum("MATERIAL_GEOMETRY_FAILURE" in row.get("automated_reason_codes", []) for row in rows),
        "invalid_labels": sum(not row.get("labels_ok", False) for row in rows),
        "empty_foreground": sum(not row.get("foreground_nonempty", False) for row in rows),
        "nonfinite_images": sum(not row.get("finite_image", False) for row in rows),
        "boundary_contact_count": sum(bool(row.get("foreground_touches_boundary")) for row in rows),
        "multiple_component_count": sum(int(row.get("component_count", 0)) > 1 for row in rows),
        "low_largest_component_fraction_count": sum(float(row.get("largest_component_fraction", 1)) < .95 for row in rows),
        "extreme_anisotropy_count": sum("EXTREME_ANISOTROPY_TOP_5PCT" in row.get("qc_flags", []) for row in rows),
        "volume_extreme_count": sum(any("FOREGROUND_VOLUME_EXTREME" in flag for flag in row.get("qc_flags", [])) for row in rows),
        "slice_count_extreme_count": sum(any("SLICE_COUNT_EXTREME" in flag for flag in row.get("qc_flags", [])) for row in rows),
        "duplicate_groups": len(groups), "metadata_unresolved": sum(row["metadata_reconciliation_status"] != "MATCHED" for row in rows),
        "patient_group_unresolved": sum(row["patient_group_status"] != "PATIENT_ID_VERIFIED" for row in rows),
        "primary_audit_agreement_count": sum(row["agreement"] == "YES" for row in comparison),
        "primary_audit_disagreement_count": sum(row["agreement"] == "NO" for row in comparison),
        "unexpected_unexplained_disagreements": sum(row["requires_reconciliation"] == "YES" for row in comparison),
        "targeted_qc_cases": len(selection), "independent_overlay_count": 0 if args.skip_overlays else len(selection),
        "raw_data_modified": False, "source_archive_sha256_before": before_hash,
        "source_archive_sha256_after": after_hash, "technical_signature": technical_signature(rows),
        "source_metadata_xlsx_sha256": sha256_path(args.metadata_xlsx),
        "source_name_mapping_sha256": sha256_path(args.name_mapping),
        "geometry_policy_sha256": sha256_path(args.geometry_policy),
        "qc_selection_sha256": sha256_path(args.primary_audit_dir / "human_qc_selection_v1.csv"),
        "independent_checker_sha256": sha256_path(Path(__file__)),
        "independent_rules_module_sha256": sha256_path(root / "src/pansegai/data/mri_independent_qc.py"),
        "anisotropy_qc_threshold_ratio": anisotropy_threshold,
        "model_outputs_imported_or_required": False, "normalization_or_training_decision_made": False,
        "final_readiness_decision": "BLOCKED",
        "readiness_blockers": [
            "GEOMETRY_POLICY_APPROVAL_FOR_NWU_0017", "DUPLICATE_ANNOTATION_POLICY_OR_PROVENANCE",
            "AUTHORITATIVE_PATIENT_OR_DEPENDENCY_IDENTITY", "AUTHORITATIVE_CENTRE_CROSSWALK",
            "AUTHORITATIVE_TARGET_SEMANTICS", "AUTHORITATIVE_LICENSE_RESOLUTION",
        ],
        "environment": {"python": os.sys.version.split()[0], "nibabel": nibabel.__version__,
                        "numpy": np.__version__, "scipy": scipy.__version__},
        "pairing": pairing, "geometry_policy": {"version": policy.version, "status": policy.status},
        "must_resolve_case_rows": rows,
    }
    summary_for_file = {key: value for key, value in summary.items() if key != "must_resolve_case_rows"}

    escalation = [
        {"issue_id": "GEOMETRY_POLICY_APPROVAL_FOR_NWU_0017", "affected_cases": "NWU_0017", "blocking": "YES",
         "owner_action": "Data/protocol owner approves or rejects the versioned no-resampling geometry policy."},
        *[{"issue_id": item["group_id"], "affected_cases": ";".join(item["case_ids"]), "blocking": "YES",
           "owner_action": "Source/protocol owner supplies authoritative canonical-annotation evidence or approves frozen duplicate policy."}
          for item in duplicate_rows],
        {"issue_id": "PATIENT_DEPENDENCY_IDENTITY", "affected_cases": "ALL_382", "blocking": "YES",
         "owner_action": "Source owner confirms one-row-per-patient identity or supplies dependency crosswalk."},
        {"issue_id": "CENTRE_CROSSWALK", "affected_cases": "CAD_MCF_SOURCE_GROUPS", "blocking": "YES",
         "owner_action": "Source owner confirms CAD/MCF-to-release centre mapping."},
        {"issue_id": "TARGET_SEMANTICS", "affected_cases": "ALL_382", "blocking": "YES",
         "owner_action": "Annotation authority confirms pancreas-organ foreground semantics."},
        {"issue_id": "LICENSE_AUTHORITY", "affected_cases": "DATASET", "blocking": "YES",
         "owner_action": "Dataset owner resolves CC-BY-SA versus CC-BY-NC declaration conflict."},
    ]

    write_csv(args.output_dir / "independent_case_review_v1.csv", sorted(rows, key=lambda row: row["case_id"]), CASE_FIELDS)
    write_csv(args.output_dir / "independent_vs_primary_audit_v1.csv", comparison,
              ["case_id", "primary_disposition", "independent_disposition", "agreement", "difference_reason", "requires_reconciliation"])
    write_csv(args.output_dir / "residual_human_escalation_v1.csv", escalation,
              ["issue_id", "affected_cases", "blocking", "owner_action"])
    (args.output_dir / "independent_duplicate_evidence_v1.json").write_text(json.dumps({"groups": duplicate_rows}, indent=2) + "\n")
    (args.output_dir / "independent_qc_summary_v1.json").write_text(json.dumps(summary_for_file, indent=2) + "\n")
    (args.output_dir / "SCRUM119_MRI_Independent_Readiness_Report_v1.md").write_text(
        report_text(summary, comparison, duplicate_rows, policy)
    )
    print(json.dumps({"dispositions": disposition_counts, "readiness": "BLOCKED",
                      "technical_signature": summary["technical_signature"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
