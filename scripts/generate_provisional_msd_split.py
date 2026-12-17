"""Generate the EXP-02A provisional MSD CT split manifest from audit metadata."""
from __future__ import annotations

import argparse
from pathlib import Path

from pansegai.data.splits import DEFAULT_SEED, audit_records_from_csv, build_provisional_manifest, write_manifest


# ---------------------------------------------------------------------------
# EXP-02A: reproducible CLI generation of the PROVISIONAL MSD CT manifest
# ---------------------------------------------------------------------------
def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=root / "reports/data_audit/msd_task07/case_metadata.csv")
    parser.add_argument("--output-dir", type=Path, default=root / "reports/experimental_protocol/provisional_msd_split_v1")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target-mapping-version", default="UNAPPROVED")
    args = parser.parse_args()
    manifest = build_provisional_manifest(audit_records_from_csv(args.metadata), seed=args.seed, target_mapping_version=args.target_mapping_version)
    write_manifest(manifest, args.output_dir / "manifest.csv", args.output_dir / "manifest.json", args.output_dir / "diagnostics.json")
    print(f"Wrote PROVISIONAL manifest for {len(manifest)} MSD CT cases to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
