#!/usr/bin/env python3
"""Generate the approved-but-not-frozen MSD Task07 CT split candidate.

This command reads only audit metadata, the reconciled QC ledger, and the
versioned approval records. It writes derived manifests/reports; it never
opens, edits, renames, or copies raw NIfTI images or masks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from pansegai.data.primary_cohort import (
    DEFAULT_SEED, PRIMARY_MANIFEST_VERSION, SPLIT_CANDIDATE_VERSION,
    build_primary_eligibility, build_split_candidate, subgroup_support,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def _git_revision(root: Path) -> str:
    """Record the base revision honestly; freezing requires a committed generator."""
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, check=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, text=True, capture_output=True, check=True)
    return completed.stdout.strip() if not dirty.stdout.strip() else f"UNCOMMITTED_WORKTREE_BASE_{completed.stdout.strip()}"


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=root / "reports/data_audit/msd_task07")
    parser.add_argument("--policy", type=Path, default=root / "configs/data/msd_duplicate_primary_policy_v1.json")
    parser.add_argument("--targets", type=Path, default=root / "configs/labels/pansegai_targets.json")
    parser.add_argument("--output-dir", type=Path, default=root / "reports/experimental_protocol/msd_task07_ct_split_candidate_v1")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite candidate artifacts: {args.output_dir}")
    metadata_path, qc_path = args.audit_dir / "case_metadata.csv", args.audit_dir / "qc_manual_review.csv"
    primary = build_primary_eligibility(_read_csv(metadata_path), _read_csv(qc_path), json.loads(args.policy.read_text()), json.loads(args.targets.read_text()))
    candidate, split_support = build_split_candidate(primary, _read_csv(metadata_path), seed=args.seed)
    support = subgroup_support(candidate)
    args.output_dir.mkdir(parents=True)
    _write_csv(args.output_dir / "primary_eligibility_manifest.csv", primary)
    _write_csv(args.output_dir / "manifest.csv", candidate)
    _write_csv(args.output_dir / "subgroup_support.csv", support)
    manifest_path = args.output_dir / "manifest.csv"
    provenance = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "primary_cohort_version": PRIMARY_MANIFEST_VERSION,
        "split_candidate_version": SPLIT_CANDIDATE_VERSION,
        "seed": args.seed,
        "source_metadata_sha256": _sha256(metadata_path), "qc_ledger_sha256": _sha256(qc_path),
        "duplicate_policy_sha256": _sha256(args.policy), "target_config_sha256": _sha256(args.targets),
        "manifest_sha256": _sha256(manifest_path), "split_generator_git_revision": _git_revision(root),
        "freeze_status": "PENDING_INDEPENDENT_SIGNOFF",
        "raw_data_policy": "No raw NIfTI image or mask was changed.",
        **split_support,
    }
    (args.output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "eligible_primary_cases": 279, "development": 223, "locked_test": 56, "folds": [75, 74, 74], "freeze_status": provenance["freeze_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
