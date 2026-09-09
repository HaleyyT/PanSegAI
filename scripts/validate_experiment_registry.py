"""Validate versioned SCRUM-97 experiment-run and protocol-deviation CSV files."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from pansegai.experiments.run_registry import validate_deviation_log, validate_run_registry


# ---------------------------------------------------------------------------
# SCRUM-97: reproducible command-line verification for registry artefacts
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=root / "reports/experiments/run_registry_v1.csv")
    parser.add_argument("--deviations", type=Path, default=root / "reports/experiments/protocol_deviation_log_v1.csv")
    args = parser.parse_args()
    issues = validate_run_registry(_read_csv(args.runs)) + validate_deviation_log(_read_csv(args.deviations))
    if issues:
        for issue in issues:
            print(f"FAIL: {issue}")
        return 1
    print(f"PASS: validated {args.runs} and {args.deviations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
