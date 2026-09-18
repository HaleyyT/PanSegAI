"""Independent, read-only MRI quality-control primitives for SCRUM-119.

This module deliberately owns its decision rules instead of reusing the primary
audit disposition.  Low-level numerical operations are deterministic and make
no model-, normalisation-, resampling-, or training-dependent decisions.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from xml.etree import ElementTree as ET

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes
from scipy.ndimage import label as connected_components


REVIEW_VERSION = "mri_independent_qc_v1"
RULESET_VERSION = "mri_independent_qc_rules_v1"
AFFINE_DIFFERENCE_REVIEW_THRESHOLD = 1e-5
VALID_DISPOSITIONS = {
    "RESOLVED", "RESOLVED_WITH_FLAG", "INVESTIGATE", "INELIGIBLE_PRIMARY",
}
HARD_FAILURES = {
    "UNREADABLE_IMAGE", "UNREADABLE_MASK", "PAIRING_FAILURE", "NOT_3D",
    "EMPTY_IMAGE", "NONFINITE_IMAGE", "NONFINITE_MASK", "INVALID_SPACING",
    "SHAPE_MISMATCH", "INVALID_LABELS", "EMPTY_FOREGROUND",
    "MATERIAL_GEOMETRY_FAILURE", "RAW_SOURCE_CHANGED",
}
BLOCKING_AMBIGUITIES = {
    "CONSTANT_IMAGE_UNCONFIRMED", "GEOMETRY_POLICY_NOT_APPROVED",
    "DUPLICATE_CONFLICT_UNRESOLVED", "PATIENT_ID_UNRESOLVED",
    "CENTRE_OR_SOURCE_CONFLICT", "TARGET_SEMANTICS_CONFLICT",
}


@dataclass(frozen=True)
class GeometryPolicy:
    """Versioned numerical thresholds plus their approval state."""

    version: str
    status: str
    max_spacing_diff_mm: float
    max_origin_diff_mm: float
    max_direction_diff: float
    max_corner_displacement_mm: float

    @classmethod
    def from_json(cls, path: Path) -> "GeometryPolicy":
        raw = json.loads(path.read_text())
        tolerance = raw["tolerances"]
        return cls(
            version=str(raw["geometry_policy_version"]),
            status=str(raw["status"]),
            max_spacing_diff_mm=float(tolerance["max_spacing_diff_mm"]),
            max_origin_diff_mm=float(tolerance["max_origin_diff_mm"]),
            max_direction_diff=float(tolerance["max_direction_diff"]),
            max_corner_displacement_mm=float(tolerance["max_corner_displacement_mm"]),
        )


def sha256_path(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def nifti_case_id(name: str) -> str:
    base = PurePosixPath(name).name
    stem = base[:-7] if base.endswith(".nii.gz") else base[:-4] if base.endswith(".nii") else base
    return stem[:-5] if stem.endswith("_0000") else stem


def source_join_key(value: str) -> str:
    base = PurePosixPath(str(value)).name
    stem = base[:-7] if base.endswith(".nii.gz") else base[:-4] if base.endswith(".nii") else base
    match = re.fullmatch(r"([A-Za-z]+)[_\- ]?(\d+)", stem.upper())
    return f"{match.group(1)}:{int(match.group(2))}" if match else stem.upper()


def pair_members(names: Iterable[str]) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    """Independently require exactly one image and mask archive member per ID."""
    images: dict[str, list[str]] = {}
    masks: dict[str, list[str]] = {}
    for name in names:
        normalized = "/" + name.lower().replace("\\", "/")
        if name.startswith("__MACOSX/") or PurePosixPath(name).name.startswith("._"):
            continue
        if not name.endswith((".nii", ".nii.gz")):
            continue
        case_id = nifti_case_id(name)
        target = images if "/imagestr/" in normalized else masks if "/labelstr/" in normalized else None
        if target is not None:
            target.setdefault(case_id, []).append(name)
    all_ids = sorted(set(images) | set(masks))
    ambiguous = [case for case in all_ids if len(images.get(case, [])) != 1 or len(masks.get(case, [])) != 1]
    pairs = {
        case: {"image_member": images[case][0], "mask_member": masks[case][0]}
        for case in all_ids if case not in ambiguous
    }
    return pairs, {
        "image_count": sum(map(len, images.values())),
        "mask_count": sum(map(len, masks.values())),
        "paired_count": len(pairs),
        "missing_images": sorted(set(masks) - set(images)),
        "missing_masks": sorted(set(images) - set(masks)),
        "duplicate_or_ambiguous_ids": ambiguous,
    }


def decoded_digest(array: np.ndarray, affine: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode())
    digest.update(json.dumps(list(values.shape), separators=(",", ":")).encode())
    digest.update(values.tobytes(order="C"))
    digest.update(np.asarray(affine, dtype="<f8").round(8).tobytes(order="C"))
    return digest.hexdigest()


def spacing(affine: np.ndarray) -> np.ndarray:
    return np.sqrt((np.asarray(affine, dtype=float)[:3, :3] ** 2).sum(axis=0))


def geometry_evidence(image: nib.spatialimages.SpatialImage, mask: nib.spatialimages.SpatialImage,
                      policy: GeometryPolicy) -> dict[str, Any]:
    image_affine = np.asarray(image.affine, dtype=float)
    mask_affine = np.asarray(mask.affine, dtype=float)
    image_spacing, mask_spacing = spacing(image_affine), spacing(mask_affine)
    spacing_valid = bool(np.isfinite(image_spacing).all() and np.isfinite(mask_spacing).all()
                         and np.all(image_spacing > 0) and np.all(mask_spacing > 0))
    if spacing_valid:
        image_direction = image_affine[:3, :3] / image_spacing
        mask_direction = mask_affine[:3, :3] / mask_spacing
        direction_difference = float(np.max(np.abs(image_direction - mask_direction)))
        spacing_difference = float(np.max(np.abs(image_spacing - mask_spacing)))
    else:
        direction_difference = spacing_difference = float("inf")
    shape = tuple(int(v) for v in image.shape[:3])
    corners = np.asarray([
        [x, y, z, 1.0]
        for x in (0, max(shape[0] - 1, 0))
        for y in (0, max(shape[1] - 1, 0))
        for z in (0, max(shape[2] - 1, 0))
    ])
    displacement = np.linalg.norm(
        (image_affine @ corners.T).T[:, :3] - (mask_affine @ corners.T).T[:, :3], axis=1,
    )
    origin_difference = float(np.linalg.norm(image_affine[:3, 3] - mask_affine[:3, 3]))
    max_corner = float(np.max(displacement))
    within_tolerance = bool(
        tuple(image.shape) == tuple(mask.shape)
        and spacing_valid
        and spacing_difference <= policy.max_spacing_diff_mm
        and origin_difference <= policy.max_origin_diff_mm
        and direction_difference <= policy.max_direction_diff
        and max_corner <= policy.max_corner_displacement_mm
        and tuple(aff2axcodes(image_affine)) == tuple(aff2axcodes(mask_affine))
    )
    image_qform, image_qcode = image.header.get_qform(coded=True)
    image_sform, image_scode = image.header.get_sform(coded=True)
    mask_qform, mask_qcode = mask.header.get_qform(coded=True)
    mask_sform, mask_scode = mask.header.get_sform(coded=True)
    return {
        "image_spacing": image_spacing.tolist(), "mask_spacing": mask_spacing.tolist(),
        "spacing_max_abs_difference_mm": spacing_difference,
        "origin_displacement_mm": origin_difference,
        "direction_cosine_max_abs_difference": direction_difference,
        "max_physical_corner_displacement_mm": max_corner,
        "affine_max_abs_difference": float(np.max(np.abs(image_affine - mask_affine))),
        "image_orientation": "".join(str(v) for v in aff2axcodes(image_affine)),
        "mask_orientation": "".join(str(v) for v in aff2axcodes(mask_affine)),
        "image_qform_code": int(image_qcode), "image_sform_code": int(image_scode),
        "mask_qform_code": int(mask_qcode), "mask_sform_code": int(mask_scode),
        "image_qform_present": image_qform is not None, "image_sform_present": image_sform is not None,
        "mask_qform_present": mask_qform is not None, "mask_sform_present": mask_sform is not None,
        "spacing_ok": spacing_valid,
        "orientation_recorded": all(v is not None for v in aff2axcodes(image_affine)),
        "shape_ok": tuple(image.shape) == tuple(mask.shape),
        "geometry_within_tolerance": within_tolerance,
        "geometry_policy_approved": policy.status == "APPROVED",
        # Differences below the primary audit's prospective 1e-5 threshold are
        # serialization noise, not a case-level policy decision.  We still
        # retain the continuous measurements in every row.
        "geometry_ok": within_tolerance and (
            float(np.max(np.abs(image_affine - mask_affine))) <= AFFINE_DIFFERENCE_REVIEW_THRESHOLD
            or policy.status == "APPROVED"
        ),
    }


def morphology_evidence(mask: np.ndarray, voxel_volume_mm3: float) -> dict[str, Any]:
    foreground = np.asarray(mask) > 0
    foreground_voxels = int(foreground.sum())
    boundary_counts = {
        "x_min": int(foreground[0, :, :].sum()) if foreground.shape[0] else 0,
        "x_max": int(foreground[-1, :, :].sum()) if foreground.shape[0] else 0,
        "y_min": int(foreground[:, 0, :].sum()) if foreground.shape[1] else 0,
        "y_max": int(foreground[:, -1, :].sum()) if foreground.shape[1] else 0,
        "z_min": int(foreground[:, :, 0].sum()) if foreground.shape[2] else 0,
        "z_max": int(foreground[:, :, -1].sum()) if foreground.shape[2] else 0,
    }
    # A boolean shell gives the unique boundary-voxel count; summing the six
    # faces directly would double-count edge and corner voxels.
    boundary_voxels = foreground_voxels
    boundary = np.zeros(foreground.shape, dtype=bool)
    if foreground.size:
        boundary[[0, -1], :, :] = True
        boundary[:, [0, -1], :] = True
        boundary[:, :, [0, -1]] = True
        boundary_voxels = int(np.count_nonzero(foreground & boundary))
    labelled, component_count = connected_components(foreground)
    components: list[dict[str, Any]] = []
    sizes = np.bincount(labelled.ravel())[1:] if component_count else np.asarray([], dtype=int)
    for label_id, size in enumerate(sizes, 1):
        coords = np.argwhere(labelled == label_id)
        low, high = coords.min(axis=0), coords.max(axis=0)
        components.append({
            "voxels": int(size),
            "volume_ml": float(size * voxel_volume_mm3 / 1000.0),
            "fraction": float(size / foreground_voxels),
            "centroid_xyz": coords.mean(axis=0).tolist(),
            "bbox_xyz": [low.astype(int).tolist(), high.astype(int).tolist()],
        })
    components.sort(key=lambda item: (-item["voxels"], item["centroid_xyz"]))
    centroid_distances = []
    if components:
        origin = np.asarray(components[0]["centroid_xyz"])
        centroid_distances = [float(np.linalg.norm(np.asarray(item["centroid_xyz"]) - origin)) for item in components[1:]]
    return {
        "foreground_voxels": foreground_voxels,
        "foreground_volume_ml": float(foreground_voxels * voxel_volume_mm3 / 1000.0),
        "foreground_touches_boundary": boundary_voxels > 0,
        "boundary_face_counts": boundary_counts,
        "boundary_foreground_voxel_count": boundary_voxels,
        "boundary_foreground_fraction": float(boundary_voxels / foreground_voxels) if foreground_voxels else 0.0,
        "component_count": int(component_count),
        "largest_component_fraction": float(components[0]["fraction"]) if components else 0.0,
        "second_largest_fraction": float(components[1]["fraction"]) if len(components) > 1 else 0.0,
        "components": components,
        "centroid_distances_from_largest_voxels": centroid_distances,
    }


def label_evidence(mask: np.ndarray, allowed: set[int] | None = None) -> dict[str, Any]:
    allowed = allowed or {0, 1}
    values = np.unique(mask)
    finite = bool(np.isfinite(values).all())
    finite_values = values[np.isfinite(values)]
    integer = bool(np.allclose(finite_values, np.round(finite_values), atol=0, rtol=0))
    labels = sorted(int(v) for v in np.round(finite_values).astype(np.int64)) if integer else []
    return {
        "observed_labels": labels,
        "finite_mask": finite,
        "labels_ok": finite and integer and set(labels).issubset(allowed),
        "foreground_nonempty": 1 in labels,
    }


def classify(reason_codes: Iterable[str], flags: Iterable[str]) -> tuple[str, str, bool]:
    """Return disposition, technical verdict, and residual-escalation indicator."""
    reasons, flag_set = set(reason_codes), set(flags)
    if reasons & HARD_FAILURES:
        return "INELIGIBLE_PRIMARY", "FAIL", False
    if reasons & BLOCKING_AMBIGUITIES:
        return "INVESTIGATE", "PASS_WITH_FLAG", True
    if flag_set:
        return "RESOLVED_WITH_FLAG", "PASS_WITH_FLAG", False
    return "RESOLVED", "PASS", False


def dependency_groups(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for row in rows:
        grouped.setdefault(str(row["image_content_sha256"]), []).append(str(row["case_id"]))
    duplicates = [sorted(case_ids) for case_ids in grouped.values() if len(case_ids) > 1]
    return {f"PANSEG_T2_IMAGE_DUP_{index:03d}": cases for index, cases in enumerate(sorted(duplicates), 1)}


def normalized_primary_disposition(value: str) -> str:
    return {
        "ELIGIBLE": "RESOLVED",
        "ELIGIBLE_WITH_FLAG": "RESOLVED_WITH_FLAG",
        "INVESTIGATE": "INVESTIGATE",
        "INELIGIBLE_PRIMARY": "INELIGIBLE_PRIMARY",
    }.get(value, "UNKNOWN")


def technical_signature(rows: Iterable[dict[str, Any]]) -> str:
    """Hash stable scientific outputs while excluding run timestamps and paths."""
    stable = [{
        key: row.get(key) for key in (
            "case_id", "source_image_sha256", "source_mask_sha256",
            "image_content_sha256", "mask_content_sha256", "automated_disposition",
            "automated_reason_codes", "dependency_group_id", "component_count",
            "largest_component_fraction", "foreground_volume_ml", "anisotropy_ratio",
        )
    } for row in sorted(rows, key=lambda item: str(item["case_id"]))]
    return sha256_bytes(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode())


def read_first_xlsx_sheet(path: Path) -> list[dict[str, Any]]:
    """Read the first simple XLSX sheet directly from its XML source evidence."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    office_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    with zipfile.ZipFile(path) as archive:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = ["".join(node.text or "" for node in item.iter(f"{{{main}}}t"))
                       for item in root.findall(f"{{{main}}}si")]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet_node = workbook.find(f".//{{{main}}}sheet")
        if sheet_node is None:
            return []
        relation_id = sheet_node.attrib[f"{{{office_rel}}}id"]
        relations = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(node.attrib["Target"] for node in relations.findall(f"{{{package_rel}}}Relationship")
                      if node.attrib["Id"] == relation_id)
        sheet_path = target if target.startswith("xl/") else str(PurePosixPath("xl") / target.lstrip("/"))
        sheet = ET.fromstring(archive.read(sheet_path))
        matrix: list[dict[int, Any]] = []
        for row in sheet.findall(f".//{{{main}}}row"):
            values: dict[int, Any] = {}
            for cell in row.findall(f"{{{main}}}c"):
                letters = "".join(char for char in cell.attrib.get("r", "A1") if char.isalpha())
                column = 0
                for letter in letters:
                    column = column * 26 + ord(letter.upper()) - 64
                raw_node = cell.find(f"{{{main}}}v")
                raw = raw_node.text if raw_node is not None else None
                kind = cell.attrib.get("t")
                if kind == "s" and raw is not None:
                    value: Any = strings[int(raw)]
                elif kind == "inlineStr":
                    inline = cell.find(f"{{{main}}}is")
                    value = "".join(node.text or "" for node in inline.iter(f"{{{main}}}t")) if inline is not None else None
                elif raw in (None, ""):
                    value = None
                else:
                    number = float(raw)
                    value = int(number) if number.is_integer() else number
                values[column - 1] = value
            matrix.append(values)
    if not matrix:
        return []
    width = max(max(row, default=-1) for row in matrix) + 1
    headers = [str(matrix[0].get(index, "")).strip() for index in range(width)]
    return [{headers[index]: row.get(index) for index in range(width) if headers[index]}
            for row in matrix[1:] if any(value not in (None, "") for value in row.values())]


def metadata_value(value: Any) -> Any:
    return "UNKNOWN" if value is None or str(value).strip().upper() in {"", "N/A", "NA", "UNKNOWN"} else value


def dice(first: np.ndarray, second: np.ndarray) -> float:
    first_binary, second_binary = np.asarray(first) > 0, np.asarray(second) > 0
    denominator = int(first_binary.sum() + second_binary.sum())
    return 1.0 if denominator == 0 else float(2 * np.logical_and(first_binary, second_binary).sum() / denominator)
