#!/usr/bin/env python3
"""Build canonical MSD Task07 content/geometry fingerprints for Kaggle source checks.

These fingerprints prove that a repackaged NIfTI has the same CT voxel values
and physical geometry even when gzip/container bytes differ. They do not
change raw images, masks, split membership, labels, or roles.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import voxel_sizes


CONTENT_HASH_VERSION = "PANSEGAI_NIFTI_CONTENT_HASH_V1"
EXPECTED_CASES = 279


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_digest(image: nib.spatialimages.SpatialImage) -> str:
    """Match the notebook's source-independent physical-geometry digest."""
    affine = np.asarray(image.affine, dtype=np.float64)
    payload = {
        "shape": [int(value) for value in image.shape],
        "spacing_mm": [round(float(value), 6) for value in voxel_sizes(affine)[:3]],
        "orientation": list(nib.aff2axcodes(affine)),
        "affine_rounded_6dp": np.round(affine, 6).tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def content_hash_3d(image: nib.spatialimages.SpatialImage, kind: str) -> str:
    """Match the notebook's gzip-independent content hash exactly."""
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3-D NIfTI, found shape={image.shape}")
    digest = hashlib.sha256()
    digest.update(f"{CONTENT_HASH_VERSION}|{kind}|shape={tuple(int(x) for x in image.shape)}|".encode())
    # Materialise once: repeatedly indexing a gzip-backed NIfTI proxy can
    # re-decompress the volume for every slice. The per-slice C-order bytes
    # below remain exactly the representation consumed by the Kaggle notebook.
    dtype = "<f4" if kind == "image" else "<i2"
    volume = np.asarray(image.dataobj, dtype=dtype, order="C")
    for z_index in range(image.shape[2]):
        values = np.asarray(volume[:, :, z_index], dtype=dtype, order="C")
        if kind == "image" and not np.isfinite(values).all():
            raise ValueError("CT contains NaN/Inf")
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"case_id", "image_sha256", "mask_sha256", "role"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"Manifest lacks required fields: {sorted(required)}")
    if len(rows) != EXPECTED_CASES or len({row["case_id"] for row in rows}) != EXPECTED_CASES:
        raise ValueError("Expected exactly 279 unique eligible MSD Task07 cases.")
    return sorted(rows, key=lambda row: row["case_id"])


def build_package(raw_root: Path, manifest_path: Path, output: Path) -> None:
    """Build a separate, immutable fingerprint package for a frozen manifest."""
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing package: {output}")
    rows = _read_manifest(manifest_path)
    output.mkdir(parents=True)
    fingerprints: list[dict[str, str]] = []
    for index, row in enumerate(rows, 1):
        case_id = row["case_id"]
        image_path = raw_root / "imagesTr" / f"{case_id}.nii.gz"
        mask_path = raw_root / "labelsTr" / f"{case_id}.nii.gz"
        if sha256_file(image_path) != row["image_sha256"] or sha256_file(mask_path) != row["mask_sha256"]:
            raise ValueError(f"Canonical raw source hash mismatch for {case_id}; aborting fingerprint generation.")
        image, mask = nib.load(str(image_path)), nib.load(str(mask_path))
        if image.shape != mask.shape or not np.allclose(image.affine, mask.affine, rtol=0.0, atol=1e-5):
            raise ValueError(f"Image/mask geometry mismatch for {case_id}")
        fingerprints.append({
            "case_id": case_id,
            "image_content_hash": content_hash_3d(image, "image"),
            "mask_content_hash": content_hash_3d(mask, "mask"),
            "image_geometry_digest": geometry_digest(image),
            "mask_geometry_digest": geometry_digest(mask),
            "raw_image_sha256": row["image_sha256"],
            "raw_mask_sha256": row["mask_sha256"],
            "content_hash_version": CONTENT_HASH_VERSION,
            "frozen_role": row["role"],
        })
        if index % 25 == 0 or index == len(rows):
            print(f"Fingerprinted {index}/{len(rows)} cases", flush=True)

    fields = list(fingerprints[0])
    with (output / "canonical_source_fingerprints.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(fingerprints)
    provenance = {
        "artifact_type": "CANONICAL_NIFTI_CONTENT_AND_GEOMETRY_FINGERPRINTS",
        "content_hash_version": CONTENT_HASH_VERSION,
        "case_count": len(fingerprints),
        "source_manifest": str(manifest_path.resolve()),
        "source_manifest_sha256": sha256_file(manifest_path),
        "raw_source": str(raw_root.resolve()),
        "raw_source_verified_against_manifest": True,
        "raw_data_policy": "No raw NIfTI image or mask was changed.",
        "purpose": "Allow strict Kaggle source-equivalence checks across gzip/container repackaging without weakening data-integrity gates.",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Canonical MSD Task07 source fingerprints v1\n\n"
        "Attach this package alongside a frozen Task07 protocol and development-only raw-data archive in Kaggle. "
        "The notebook uses its content and geometry hashes only if raw file-byte hashes differ. It does not relax "
        "membership, split, label, or geometry checks.\n",
        encoding="utf-8",
    )
    files = ("canonical_source_fingerprints.csv", "provenance.json", "README.md")
    (output / "SHA256SUMS").write_text("\n".join(f"{sha256_file(output / name)}  {name}" for name in files) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zip", action="store_true", help="Also create <output>.zip after successful validation.")
    args = parser.parse_args()
    build_package(args.raw_root, args.manifest, args.output)
    if args.zip:
        shutil.make_archive(str(args.output), "zip", args.output.parent, args.output.name)
    print(f"Created canonical fingerprint package: {args.output}")


if __name__ == "__main__":
    main()
