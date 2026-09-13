#!/usr/bin/env python3
"""Materialise the small, raw-data-free Kaggle input for formal CT comparison.

The canonical experimental evidence remains under ``reports/experimental_protocol``.
This command only makes a byte-verified upload copy of the manifest/provenance
files Kaggle needs; it never packages or changes a CT volume, label, prediction,
or raw source file.
"""
from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "experimental_protocol" / "msd_task07_ct_split_frozen_v1"
TARGET = ROOT / "data" / "kaggle_uploads" / "pansegai_msd_ct_frozen_protocol_v1"
ZIP_TARGET = TARGET.parent / "pansegai_msd_ct_frozen_protocol_v1.zip"
ARTIFACTS = (
    "manifest.csv",
    "primary_eligibility_manifest.csv",
    "provenance.json",
    "subgroup_support.csv",
    "README.md",
)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> int:
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Canonical frozen artifact is missing: {SOURCE}")
    missing = [name for name in ARTIFACTS if not (SOURCE / name).is_file()]
    if missing:
        raise FileNotFoundError("Canonical frozen artifact is incomplete: " + ", ".join(missing))

    TARGET.mkdir(parents=True, exist_ok=True)
    checksums: list[str] = []
    for name in ARTIFACTS:
        source, target = SOURCE / name, TARGET / name
        if not target.is_file() or digest(target) != digest(source):
            shutil.copy2(source, target)
        if digest(target) != digest(source):
            raise RuntimeError(f"Copy verification failed: {name}")
        checksums.append(f"{digest(target)}  {name}")
    (TARGET / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
    # Kaggle accepts ZIP uploads conveniently. Store only root-level, explicit
    # evidence files: no macOS resource forks, directory metadata, raw NIfTI,
    # predictions, or any glob-selected extras can enter this archive.
    with zipfile.ZipFile(ZIP_TARGET, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in (*ARTIFACTS, "SHA256SUMS"):
            archive.write(TARGET / name, arcname=name)
    print(f"Kaggle protocol input ready: {TARGET}")
    print(f"Kaggle protocol ZIP ready: {ZIP_TARGET}")
    for line in checksums:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
