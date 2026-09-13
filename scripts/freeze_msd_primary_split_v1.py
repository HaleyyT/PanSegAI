#!/usr/bin/env python3
"""Freeze the reviewed MSD Task07 CT split without changing any membership.

SCRUM-66 SUMMARY
================
This command converts the separately reviewed candidate artifact into a new
``FROZEN v1`` artifact. It never rewrites the candidate, audit, eligibility
ledger, or raw NIfTI files. Before writing, it requires a PASS protocol-review
record and rechecks all 279 included source image/mask hashes against the raw
canonical ``.nii.gz`` files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from pansegai.data.primary_cohort import (
    FROZEN_SPLIT_STATUS,
    FROZEN_SPLIT_VERSION,
    validate_frozen_split,
    validate_split_candidate,
)
from pansegai.experiments.protocol import validate_protocol
from pansegai.experiments.protocol_review import unresolved_gates, validate_protocol_review


# ---------------------------------------------------------------------------
# SCRUM-66: freeze by verified copy, never by regenerating or editing raw data
# ---------------------------------------------------------------------------
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, check=True,
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, text=True, capture_output=True, check=True,
    )
    revision = completed.stdout.strip()
    return revision if not dirty.stdout.strip() else f"UNCOMMITTED_WORKTREE_BASE_{revision}"


def validate_raw_hashes(rows: list[dict[str, str]], raw_root: Path) -> dict[str, object]:
    """Verify only the canonical included files and document ignored extras."""
    errors: list[str] = []
    for row in rows:
        case_id = row["case_id"]
        image = raw_root / "imagesTr" / f"{case_id}.nii.gz"
        mask = raw_root / "labelsTr" / f"{case_id}.nii.gz"
        if not image.is_file() or not mask.is_file():
            errors.append(f"{case_id}: canonical .nii.gz image/mask missing")
            continue
        if sha256(image) != row["image_sha256"]:
            errors.append(f"{case_id}: image SHA-256 mismatch")
        if sha256(mask) != row["mask_sha256"]:
            errors.append(f"{case_id}: mask SHA-256 mismatch")
    if errors:
        raise RuntimeError("Raw-source verification failed:\n- " + "\n- ".join(errors))

    noncanonical = sorted(
        str(path.relative_to(raw_root))
        for directory in (raw_root / "imagesTr", raw_root / "labelsTr")
        for path in directory.glob("*.nii")
    )
    # The known extra label is excluded from the primary cohort and is never
    # opened by this workflow. Its existence is preserved as provenance rather
    # than deleted or silently treated as a replacement reference.
    allowed_noncanonical = ["labelsTr/pancreas_290.nii"]
    if noncanonical != allowed_noncanonical:
        raise RuntimeError(
            "Unexpected noncanonical raw NIfTI files; resolve provenance before freeze: " + repr(noncanonical)
        )
    return {
        "included_cases_hash_verified": len(rows),
        "canonical_extension": ".nii.gz",
        "ignored_noncanonical_files": noncanonical,
        "ignored_noncanonical_rationale": (
            "pancreas_290.nii is an unreferenced auxiliary raw label. pancreas_290 is excluded from the "
            "primary cohort under MSD_DUP_001; the file was not opened, renamed, deleted, or substituted."
        ),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-dir", type=Path,
        default=root / "reports/experimental_protocol/msd_task07_ct_split_candidate_v1",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=root / "reports/experimental_protocol/msd_task07_ct_split_frozen_v1",
    )
    parser.add_argument("--raw-root", type=Path, default=root / "data/raw/Task07_Pancreas")
    parser.add_argument(
        "--review", type=Path, default=root / "configs/experiments/protocol_review_v1.json",
    )
    parser.add_argument(
        "--protocol", type=Path, default=root / "configs/experiments/experimental_protocol_v1.json",
    )
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite frozen evidence: {args.output_dir}")
    review = json.loads(args.review.read_text())
    review_issues = validate_protocol_review(review)
    if review_issues or review.get("review_outcome") != "PASS" or unresolved_gates(review):
        raise RuntimeError(
            "Freeze requires a complete PASS protocol review with no unresolved gates: "
            + "; ".join(review_issues + unresolved_gates(review))
        )
    protocol = json.loads(args.protocol.read_text())
    protocol_issues = validate_protocol(protocol)
    if protocol_issues or protocol.get("split_policy", {}).get("status") != "FROZEN":
        raise RuntimeError("Freeze requires the approved protocol to declare split_policy.status=FROZEN: " + "; ".join(protocol_issues))

    candidate = read_csv(args.candidate_dir / "manifest.csv")
    validate_split_candidate(candidate)
    frozen = [
        {
            **row,
            "manifest_version": FROZEN_SPLIT_VERSION,
            "manifest_status": FROZEN_SPLIT_STATUS,
        }
        for row in candidate
    ]
    validate_frozen_split(frozen)
    raw_verification = validate_raw_hashes(frozen, args.raw_root)

    args.output_dir.mkdir(parents=True)
    write_csv(args.output_dir / "manifest.csv", frozen)
    for filename in ("primary_eligibility_manifest.csv", "subgroup_support.csv"):
        shutil.copy2(args.candidate_dir / filename, args.output_dir / filename)
    manifest_sha = sha256(args.output_dir / "manifest.csv")
    provenance = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "freeze_status": FROZEN_SPLIT_STATUS,
        "frozen_manifest_version": FROZEN_SPLIT_VERSION,
        "candidate_manifest_path": str(args.candidate_dir / "manifest.csv"),
        "candidate_manifest_sha256": sha256(args.candidate_dir / "manifest.csv"),
        "frozen_manifest_sha256": manifest_sha,
        "membership_changed_from_candidate": False,
        "review_record": str(args.review),
        "protocol_record": str(args.protocol),
        "raw_data_policy": "No raw NIfTI image or mask was changed.",
        "raw_source_verification": raw_verification,
        "freeze_generator_git_revision": git_revision(root),
    }
    (args.output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (args.output_dir / "README.md").write_text(
        "# MSD Task07 CT frozen split v1\n\n"
        "**Status:** `FROZEN`\n\n"
        "This is a verified, immutable copy of the reviewed candidate. It contains 279 primary-eligible MSD CT cases: "
        "223 development cases with one OOF fold each and 56 locked internal-test cases. `pancreas_290` and "
        "`pancreas_291` are excluded under the approved exact-duplicate/conflicting-annotation policy.\n\n"
        "Use development cases only for fingerprinting, planning, preprocessing, training, checkpoint selection, and failure analysis. "
        "Do not open locked internal-test cases until the model and protocol are frozen for final confirmation.\n"
    )
    print(json.dumps({
        "output_dir": str(args.output_dir), "status": FROZEN_SPLIT_STATUS,
        "manifest_sha256": manifest_sha, **raw_verification,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
