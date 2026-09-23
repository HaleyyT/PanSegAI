#!/usr/bin/env python3
"""Build a clean, development-only Kaggle upload from a frozen MSD manifest.

The archive has a unique top-level directory to avoid name conflicts in
Kaggle's extraction step. It contains only development image/label pairs,
never the locked internal-test cases, imagesTs, macOS metadata, or rewritten
masks. Every selected raw file is SHA-256 checked against the frozen manifest.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import zipfile
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def development_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = [row for row in rows if row.get("role") == "development"]
    if len(rows) != 279 or len(selected) != 223:
        raise ValueError("Frozen manifest must contain 279 cases with exactly 223 development cases.")
    if {row.get("target_mapping_version") for row in selected} != {"pansegai_pancreas_tumour_union_ct_v1"}:
        raise ValueError("Manifest does not declare the tumour-merged target version.")
    if any(not row.get("image_sha256") or not row.get("mask_sha256") for row in selected):
        raise ValueError("Every selected case must have immutable image and mask hashes.")
    return sorted(selected, key=lambda row: row["case_id"])


def build_archive(raw_root: Path, manifest_path: Path, output_zip: Path, archive_root: str) -> None:
    """Write a verified raw-data archive without changing its NIfTI contents."""
    if not archive_root or "/" in archive_root or "\\" in archive_root:
        raise ValueError("archive_root must be one safe directory name.")
    rows = development_rows(manifest_path)
    if output_zip.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {output_zip}")
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    readme = f"""# MSD Task07 CT — frozen development-only source package

This archive contains exactly 223 raw MSD Task07 development image/label pairs
selected by the frozen tumour-merged protocol. It intentionally excludes all
56 locked internal-test cases, imagesTs, `__MACOSX`, and `.DS_Store` files.

Raw labels are unchanged. Apply target mapping only in a versioned derived
dataset or evaluation step:

* 0 -> 0: background
* 1 -> 1: pancreas
* 2 -> 1: tumour/mass merged into pancreatic foreground

Attach the matching `pansegai_msd_ct_tumour_merged_protocol_v1.zip` to the
Kaggle notebook as well. Do not use this archive for final locked-test results.
"""
    # NIfTI files are already gzip-compressed. Storing them avoids a slow,
    # ineffective second compression pass while retaining normal ZIP layout.
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        archive.writestr(f"{archive_root}/", b"")
        for row in rows:
            case_id = row["case_id"]
            pairs = (
                (raw_root / "imagesTr" / f"{case_id}.nii.gz", row["image_sha256"], f"imagesTr/{case_id}.nii.gz"),
                (raw_root / "labelsTr" / f"{case_id}.nii.gz", row["mask_sha256"], f"labelsTr/{case_id}.nii.gz"),
            )
            for path, expected_hash, relative_name in pairs:
                if not path.is_file():
                    raise FileNotFoundError(f"Frozen development source file is missing: {path}")
                observed_hash = sha256(path)
                if observed_hash != expected_hash:
                    raise ValueError(f"Hash mismatch for {path}; refusing to package a non-canonical source.")
                archive.write(path, arcname=f"{archive_root}/{relative_name}")
        archive.writestr(f"{archive_root}/README.md", readme.encode("utf-8"))

    # Confirm the final archive contains the intended 446 NIfTIs and nothing
    # that could leak a locked case or trigger macOS extraction collisions.
    with zipfile.ZipFile(output_zip) as archive:
        names = archive.namelist()
    nifti_names = [name for name in names if name.endswith(".nii.gz")]
    if len(nifti_names) != 446 or any("__MACOSX" in name or ".DS_Store" in name for name in names):
        raise RuntimeError("Generated archive failed its final content check.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="Task07 raw directory containing imagesTr/ and labelsTr/.")
    parser.add_argument("--manifest", type=Path, required=True, help="Tumour-merged frozen protocol manifest.csv.")
    parser.add_argument("--output", type=Path, required=True, help="New ZIP path; must not already exist.")
    parser.add_argument("--archive-root", required=True, help="Unique top-level folder to put inside the ZIP.")
    args = parser.parse_args()
    build_archive(args.raw_root, args.manifest, args.output, args.archive_root)
    print(f"Created verified development-only archive: {args.output}")


if __name__ == "__main__":
    main()
