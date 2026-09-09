"""Validate the prospective SCRUM-96 MSD duplicate-policy decision record."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pansegai.data.duplicate_policy import validate_duplicate_primary_policy


# ---------------------------------------------------------------------------
# SCRUM-96: command-line guard before policy is used by split generation
# ---------------------------------------------------------------------------
def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=root / "configs/data/msd_duplicate_primary_policy_v1.json")
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text())
    issues = validate_duplicate_primary_policy(policy)
    if issues:
        for issue in issues:
            print(f"FAIL: {issue}")
        return 1
    print(f"PASS: {args.policy} is a valid {policy['status']} duplicate-policy record")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
