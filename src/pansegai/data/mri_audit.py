"""Read-only audit primitives for the PanSegData T2 MRI source.

The audit separates technical validity from scientific eligibility.  A readable,
well-paired case can pass the automated checks while the dataset remains blocked
for formal training by unresolved target semantics, patient grouping, licensing,
or centre provenance.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import numpy as np
from nibabel.orientations import aff2axcodes
from scipy.ndimage import label as connected_components


MRI_TARGET_VERSION = "pansegai_mri_pancreas_organ_t2_candidate_v1"
AUDIT_VERSION = "pansegdata_t2_audit_v1"
ANISOTROPY_DESCRIPTIVE_THRESHOLD = 3.0
ANISOTROPY_QC_PERCENTILE = 95.0
LOW_LARGEST_COMPONENT_FRACTION_THRESHOLD = 0.95


def nifti_stem(name: str) -> str:
    """Return a NIfTI basename without ``.nii``/``.nii.gz``."""
    base = PurePosixPath(name).name
    if base.endswith(".nii.gz"):
        return base[:-7]
    if base.endswith(".nii"):
        return base[:-4]
    return base


def released_case_id(name: str) -> str:
    """Normalize nnU-Net image and label names to one released case ID."""
    stem = nifti_stem(name)
    return stem[:-5] if stem.endswith("_0000") else stem


def source_key(value: str) -> str:
    """Normalize source IDs while preserving the source-centre prefix.

    This is a deterministic metadata join key, not a claim that the source image
    identifier is a verified patient identifier.
    """
    stem = nifti_stem(str(value)).upper()
    match = re.fullmatch(r"([A-Z]+)[_\- ]?(\d+)", stem)
    return f"{match.group(1)}:{int(match.group(2))}" if match else stem


def sha256_stream(handle: Any, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(block_size), b""):
        digest.update(block)
    return digest.hexdigest()


def affine_digest(affine: np.ndarray) -> str:
    rounded = np.asarray(affine, dtype="<f8").round(8)
    return hashlib.sha256(rounded.tobytes(order="C")).hexdigest()


def content_digest(data: np.ndarray, affine: np.ndarray) -> str:
    """Hash decoded voxel values plus geometry, independent of gzip packaging."""
    array = np.ascontiguousarray(data)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(array.tobytes(order="C"))
    digest.update(np.asarray(affine, dtype="<f8").round(8).tobytes(order="C"))
    return digest.hexdigest()


def spacing_from_affine(affine: np.ndarray) -> tuple[float, float, float]:
    return tuple(float(value) for value in np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))


def geometry_issues(image: Any, mask: Any, tolerance: float = 1e-5) -> list[str]:
    issues: list[str] = []
    if len(image.shape) != 3 or len(mask.shape) != 3:
        issues.append("not_3d")
    if image.shape[:3] != mask.shape[:3]:
        issues.append("shape_mismatch")
    if not np.allclose(image.affine, mask.affine, atol=tolerance, rtol=0):
        issues.append("affine_mismatch")
    spacing = spacing_from_affine(image.affine)
    if not all(math.isfinite(value) and value > 0 for value in spacing):
        issues.append("invalid_spacing")
    return issues


def geometry_comparison(image: Any, mask: Any) -> dict[str, Any]:
    """Compare image/mask physical geometry beyond a single affine tolerance.

    Corner displacement expresses the practical physical-space consequence of
    an affine difference. Header form codes are retained because a plausible
    overlay in array space does not prove that NIfTI world geometry is sound.
    """
    image_affine = np.asarray(image.affine, dtype=float)
    mask_affine = np.asarray(mask.affine, dtype=float)
    image_spacing = np.asarray(spacing_from_affine(image_affine))
    mask_spacing = np.asarray(spacing_from_affine(mask_affine))
    image_directions = image_affine[:3, :3] / image_spacing
    mask_directions = mask_affine[:3, :3] / mask_spacing
    shape = tuple(int(value) for value in image.shape[:3])
    corners = np.asarray([
        [x, y, z, 1.0]
        for x in (0, max(shape[0] - 1, 0))
        for y in (0, max(shape[1] - 1, 0))
        for z in (0, max(shape[2] - 1, 0))
    ])
    image_world = (image_affine @ corners.T).T[:, :3]
    mask_world = (mask_affine @ corners.T).T[:, :3]
    displacement = np.linalg.norm(image_world - mask_world, axis=1)
    image_qform, image_qform_code = image.header.get_qform(coded=True)
    image_sform, image_sform_code = image.header.get_sform(coded=True)
    mask_qform, mask_qform_code = mask.header.get_qform(coded=True)
    mask_sform, mask_sform_code = mask.header.get_sform(coded=True)
    return {
        "image_spacing_mm_xyz": image_spacing.tolist(),
        "mask_spacing_mm_xyz": mask_spacing.tolist(),
        "spacing_max_abs_difference_mm": float(np.max(np.abs(image_spacing - mask_spacing))),
        "origin_displacement_mm": float(np.linalg.norm(image_affine[:3, 3] - mask_affine[:3, 3])),
        "direction_cosine_max_abs_difference": float(np.max(np.abs(image_directions - mask_directions))),
        "corner_displacement_mean_mm": float(displacement.mean()),
        "corner_displacement_max_mm": float(displacement.max()),
        "image_qform_code": int(image_qform_code),
        "image_sform_code": int(image_sform_code),
        "mask_qform_code": int(mask_qform_code),
        "mask_sform_code": int(mask_sform_code),
        "image_qform_present": image_qform is not None,
        "image_sform_present": image_sform is not None,
        "mask_qform_present": mask_qform is not None,
        "mask_sform_present": mask_sform is not None,
    }


def mask_morphology(mask: np.ndarray) -> dict[str, Any]:
    """Summarise binary foreground using 3-D face-connected components.

    ``scipy.ndimage.label`` uses its rank-3 cross structuring element by
    default, i.e. 6-connectivity.  Recording that choice is important because
    18- or 26-connectivity can produce different component counts.
    """
    foreground = mask > 0
    voxels = int(np.count_nonzero(foreground))
    if not voxels:
        return {
            "foreground_voxels": 0,
            "component_count": 0,
            "largest_component_fraction": 0.0,
            "small_components_le_10_voxels": 0,
            "bbox_dimensions_voxels": [0, 0, 0],
            "foreground_touches_boundary": False,
            "boundary_axes": [],
        }
    labelled, count = connected_components(foreground)
    sizes = np.bincount(labelled.ravel())[1:]
    coordinates = np.argwhere(foreground)
    lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
    boundary_axes = [
        axis for axis, (lo, hi, size) in enumerate(zip(lower, upper, foreground.shape, strict=True))
        if int(lo) == 0 or int(hi) == int(size) - 1
    ]
    return {
        "foreground_voxels": voxels,
        "component_count": int(count),
        "largest_component_fraction": float(sizes.max() / voxels),
        "small_components_le_10_voxels": int(np.count_nonzero(sizes <= 10)),
        "bbox_dimensions_voxels": (upper - lower + 1).astype(int).tolist(),
        "foreground_touches_boundary": bool(boundary_axes),
        "boundary_axes": boundary_axes,
    }


def validate_labels(mask: np.ndarray) -> tuple[list[int], list[str]]:
    values = np.unique(mask)
    issues: list[str] = []
    if not np.isfinite(values).all():
        issues.append("nonfinite_mask_values")
    finite = values[np.isfinite(values)]
    if finite.size and not np.allclose(finite, np.round(finite), atol=0, rtol=0):
        issues.append("noninteger_mask_values")
    labels = sorted(int(value) for value in np.round(finite).astype(np.int64))
    if any(value not in (0, 1) for value in labels):
        issues.append("unexpected_label_ids")
    if 1 not in labels:
        issues.append("empty_pancreas_foreground")
    return labels, issues


def technical_disposition(issues: Iterable[str], flags: Iterable[str]) -> str:
    issue_set = set(issues)
    fatal = {
        "unreadable", "not_3d", "shape_mismatch",
        "invalid_spacing", "nonfinite_image_values", "nonfinite_mask_values",
        "noninteger_mask_values", "empty_pancreas_foreground",
    }
    investigate = {"unexpected_label_ids", "metadata_unmatched", "affine_mismatch"}
    if issue_set & fatal:
        return "INELIGIBLE_PRIMARY"
    if issue_set & investigate:
        return "INVESTIGATE"
    return "ELIGIBLE_WITH_FLAG" if set(flags) else "ELIGIBLE"


def pair_archive_members(names: Iterable[str]) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    images: dict[str, list[str]] = defaultdict(list)
    masks: dict[str, list[str]] = defaultdict(list)
    for name in names:
        if name.startswith("__MACOSX/") or PurePosixPath(name).name.startswith("._"):
            continue
        if not name.endswith((".nii", ".nii.gz")):
            continue
        identifier = released_case_id(name)
        normalized = "/" + name.lower().replace("\\", "/")
        if "/imagestr/" in normalized:
            images[identifier].append(name)
        elif "/labelstr/" in normalized:
            masks[identifier].append(name)
    all_ids = sorted(set(images) | set(masks))
    # Missing-pair diagnostics must not create empty defaultdict entries: doing
    # so erased the missing-image/mask set differences below.
    duplicates = sorted(identifier for identifier in all_ids if len(images.get(identifier, [])) != 1 or len(masks.get(identifier, [])) != 1)
    pairs = {
        identifier: {"image_member": images[identifier][0], "mask_member": masks[identifier][0]}
        for identifier in all_ids if len(images.get(identifier, [])) == 1 and len(masks.get(identifier, [])) == 1
    }
    diagnostics = {
        "image_count": sum(len(value) for value in images.values()),
        "mask_count": sum(len(value) for value in masks.values()),
        "paired_count": len(pairs),
        "missing_masks": sorted(set(images) - set(masks)),
        "missing_images": sorted(set(masks) - set(images)),
        "duplicate_or_ambiguous_ids": duplicates,
    }
    return pairs, diagnostics


@dataclass(frozen=True)
class MappingRecord:
    source_filename: str
    source_key: str
    released_case_id: str


def included_mapping(mapping: dict[str, str]) -> dict[str, MappingRecord]:
    result: dict[str, MappingRecord] = {}
    for source_name, released_name in mapping.items():
        if released_name == "Not included":
            continue
        identifier = released_case_id(released_name)
        if identifier in result:
            raise ValueError(f"Mapping has duplicate released case ID: {identifier}")
        result[identifier] = MappingRecord(source_name, source_key(source_name), identifier)
    return result


def duplicate_groups(rows: list[dict[str, Any]], digest_field: str, prefix: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        digest = str(row.get(digest_field, ""))
        if digest:
            grouped[digest].append(str(row["case_id"]))
    result = []
    for index, (digest, identifiers) in enumerate(
        sorted((item for item in grouped.items() if len(item[1]) > 1), key=lambda item: item[1]), 1
    ):
        result.append({
            "group_id": f"{prefix}_{index:03d}",
            "digest": digest,
            "case_ids": sorted(identifiers),
            "case_count": len(identifiers),
        })
    return result


def distribution(values: Iterable[float]) -> dict[str, float | None]:
    array = np.asarray([value for value in values if math.isfinite(float(value))], dtype=float)
    if not array.size:
        return {key: None for key in ("min", "p05", "median", "mean", "p95", "max")}
    return {
        "min": float(array.min()),
        "p05": float(np.percentile(array, 5)),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def centre_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row.get("centre", "UNKNOWN")) or "UNKNOWN" for row in rows).items()))


def orientation(affine: np.ndarray) -> list[str]:
    return [str(value) for value in aff2axcodes(affine)]
