"""Validate and report the SCRUM-62 CT experimental-protocol review record."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pansegai.experiments.protocol import validate_protocol
from pansegai.experiments.protocol_review import unresolved_gates, validate_protocol_review


# ---------------------------------------------------------------------------
# SCRUM-62: a reproducible review report, not automatic protocol approval
# ---------------------------------------------------------------------------
def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=root / "configs/experiments/experimental_protocol_v1.json")
    parser.add_argument("--review", type=Path, default=root / "configs/experiments/protocol_review_v1.json")
    parser.add_argument("--require-pass", action="store_true", help="Fail unless the review outcome is PASS.")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    review = json.loads(args.review.read_text())
    issues = validate_protocol(protocol) + validate_protocol_review(review)
    if issues:
        for issue in issues:
            print(f"FAIL: {issue}")
        return 1
    outcome = review["review_outcome"]
    unresolved = unresolved_gates(review)
    print(f"VALID REVIEW: {outcome}; unresolved gates: {', '.join(unresolved) or 'none'}")
    if args.require_pass and outcome != "PASS":
        print("FAIL: protocol is not approved; resolve the listed gates before formal training or locked-test use.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
