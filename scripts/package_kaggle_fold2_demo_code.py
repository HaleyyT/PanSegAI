#!/usr/bin/env python3
"""Create the small source-only input archive for the Kaggle live-demo notebook."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "kaggle_uploads" / "pansegai_fold2_demo_code_v1.zip"


def main() -> None:
    """Package only installable source and package metadata, never data/models."""
    files = [ROOT / "pyproject.toml", ROOT / "README.md"]
    files.extend(sorted((ROOT / "src" / "pansegai").rglob("*.py")))
    if any(not path.is_file() for path in files):
        missing = [str(path) for path in files if not path.is_file()]
        raise RuntimeError(f"Cannot package missing files: {missing}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes; {len(files)} files)")


if __name__ == "__main__":
    main()
