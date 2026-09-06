"""Generate SCRUM-88 outcome-independent 20% versus 25% split-support review."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pansegai.data.splits import DEFAULT_SEED, audit_records_from_csv
from pansegai.data.subgroup_support import compare_holdout_candidates, validate_subgroup_definitions


# ---------------------------------------------------------------------------
# SCRUM-88: reproducible pre-freeze subgroup support review
# ---------------------------------------------------------------------------
def _markdown(review: dict) -> str:
    lines = ["# MSD CT subgroup feasibility review v1", "", "**Status:** PROVISIONAL --- NOT A SPLIT FREEZE.", ""]
    lines += ["This report compares 20% and 25% locked-internal-test candidates using audit metadata only. No model outcomes are read.", ""]
    for label, candidate in review["candidates"].items():
        lines += [f"## {label.replace('_', ' ')}", "", "| Subgroup | Units overall | Internal test | Fold 0 | Fold 1 | Fold 2 | Status |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        for subgroup, result in candidate["subgroups"].items():
            counts = result["partition_independent_unit_counts"]
            lines.append(
                f"| {subgroup} | {result['matching_independent_split_units']} | {counts['internal_test']} | "
                f"{counts['validation_fold_0']} | {counts['validation_fold_1']} | {counts['validation_fold_2']} | {result['support_status']} |"
            )
        lines.append("")
    lines += ["## Decision rule", "", review["decision_rule"], ""]
    return "\n".join(lines)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=root / "reports/data_audit/msd_task07/case_metadata.csv")
    parser.add_argument("--definitions", type=Path, default=root / "configs/experiments/subgroup_definitions_v1.json")
    parser.add_argument("--output-dir", type=Path, default=root / "reports/experimental_protocol/subgroup_support_review_v1")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    definitions = json.loads(args.definitions.read_text())
    issues = validate_subgroup_definitions(definitions)
    if issues:
        raise ValueError("Invalid subgroup definitions: " + " ".join(issues))
    review = compare_holdout_candidates(audit_records_from_csv(args.metadata), definitions, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "subgroup_support_review.json").write_text(json.dumps(review, indent=2) + "\n")
    (args.output_dir / "subgroup_support_review.md").write_text(_markdown(review))
    print(f"Wrote outcome-independent subgroup review to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
