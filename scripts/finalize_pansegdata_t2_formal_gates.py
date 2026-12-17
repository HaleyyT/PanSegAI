#!/usr/bin/env python3
"""Verify whether PanSegData T2 governance and human-QC gates are closed.

This script never approves a policy and never fills reviewer fields. It checks
the versioned decisions and ledgers after named team members have completed
them, then writes one machine-readable gate result for the split/preprocessing
handoff. A blocked result is evidence, not an execution failure.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ALLOWED_QC_VALUES = {"PASS", "CONCERN", "FAIL"}
ALLOWED_DISPOSITIONS = {"ELIGIBLE", "ELIGIBLE_WITH_FLAG", "INELIGIBLE_PRIMARY"}
PRIMARY_EVIDENCE_FIELDS = (
    "anatomical_coverage",
    "image_mask_alignment",
    "artifact_or_motion",
    "annotation_plausibility",
)


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [{key: (value or "").strip() for key, value in row.items()} for row in csv.DictReader(handle)]


def primary_review_issues(rows: list[dict[str, str]]) -> list[str]:
    issues: list[str] = []
    if len(rows) != 83:
        issues.append(f"Expected 83 primary-QC rows; observed {len(rows)}.")
    for row in rows:
        case_id = row.get("case_id", "UNKNOWN")
        if row.get("review_status") != "COMPLETE":
            issues.append(f"{case_id}: primary review is not COMPLETE.")
            continue
        if not row.get("reviewer") or not row.get("review_date"):
            issues.append(f"{case_id}: primary reviewer identity/date missing.")
        for field in PRIMARY_EVIDENCE_FIELDS:
            if row.get(field) not in ALLOWED_QC_VALUES:
                issues.append(f"{case_id}: invalid or missing {field}.")
        if row.get("final_disposition") not in ALLOWED_DISPOSITIONS:
            issues.append(f"{case_id}: unresolved or invalid final_disposition.")
    return issues


def reconciliation_issues(rows: list[dict[str, str]], primary: dict[str, dict[str, str]]) -> list[str]:
    issues: list[str] = []
    if len(rows) != 83:
        issues.append(f"Expected 83 reconciliation rows; observed {len(rows)}.")
    for row in rows:
        case_id = row.get("case_id", "UNKNOWN")
        primary_row = primary.get(case_id, {})
        mandatory = row.get("second_review_required") == "YES" or primary_row.get("final_disposition") == "INELIGIBLE_PRIMARY"
        if not mandatory:
            continue
        if row.get("record_status") != "COMPLETE":
            issues.append(f"{case_id}: mandatory second-review record is not COMPLETE.")
            continue
        required = (
            "primary_reviewer", "primary_review_date", "primary_disposition",
            "second_reviewer", "second_review_date", "second_disposition",
            "agreement_status", "evidence_links",
        )
        missing = [field for field in required if not row.get(field)]
        if missing:
            issues.append(f"{case_id}: second-review record missing {', '.join(missing)}.")
        if row.get("primary_reviewer") == row.get("second_reviewer"):
            issues.append(f"{case_id}: primary and second reviewers must differ.")
        if row.get("agreement_status") == "DISAGREE":
            reconciliation = ("reconciler", "reconciliation_date", "reconciled_disposition", "reconciliation_rationale")
            missing_reconciliation = [field for field in reconciliation if not row.get(field)]
            if missing_reconciliation:
                issues.append(f"{case_id}: disagreement missing reconciliation evidence: {', '.join(missing_reconciliation)}.")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ROOT / "configs/labels/pansegai_mri_pancreas_organ_t2_candidate_v1.json")
    parser.add_argument("--geometry", type=Path, default=ROOT / "configs/geometry/pansegdata_t2_geometry_policy_v1.json")
    parser.add_argument("--identity", type=Path, default=ROOT / "configs/data/pansegdata_t2_identity_centre_policy_candidate_v1.json")
    parser.add_argument("--duplicates", type=Path, default=ROOT / "configs/data/pansegdata_t2_duplicate_dependency_policy_candidate_v1.json")
    parser.add_argument("--licence", type=Path, default=ROOT / "configs/data/pansegdata_t2_license_decision_v1.json")
    parser.add_argument("--primary-qc", type=Path, default=ROOT / "reports/data_audit/pansegdata_t2/human_qc_review_v1.csv")
    parser.add_argument("--reconciliation", type=Path, default=ROOT / "reports/data_audit/pansegdata_t2/human_qc_reconciliation_v1.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/preprocessing/pansegdata_t2/formal_gate_verification_v1.json")
    args = parser.parse_args()

    configs = {
        "TARGET_SEMANTICS_FROZEN": (args.target, "FROZEN"),
        "IMAGE_MASK_GEOMETRY_APPROVED": (args.geometry, "FROZEN"),
        "PATIENT_GROUP_AND_CENTRE_POLICY_FROZEN": (args.identity, "FROZEN"),
        "DUPLICATE_POLICY_FROZEN": (args.duplicates, "FROZEN"),
        "LICENSE_USAGE_STATUS_DOCUMENTED": (args.licence, "DOCUMENTED"),
    }
    gates: dict[str, dict[str, Any]] = {}
    for gate, (path, required) in configs.items():
        observed = str(read_json(path).get("status", "UNKNOWN"))
        gates[gate] = {
            "status": "PASS" if observed == required else "BLOCKED",
            "observed": observed,
            "required": required,
            "evidence_path": str(path.relative_to(ROOT)),
        }

    primary_rows = read_csv(args.primary_qc)
    primary_issues = primary_review_issues(primary_rows)
    primary_lookup = {row.get("case_id", ""): row for row in primary_rows}
    reconciliation_rows = read_csv(args.reconciliation)
    second_issues = reconciliation_issues(reconciliation_rows, primary_lookup)
    mandatory_second_count = sum(
        row.get("second_review_required") == "YES"
        or primary_lookup.get(row.get("case_id", ""), {}).get("final_disposition") == "INELIGIBLE_PRIMARY"
        for row in reconciliation_rows
    )
    gates["HUMAN_QC_COMPLETE"] = {
        "status": "PASS" if not primary_issues else "BLOCKED",
        "complete": sum(row.get("review_status") == "COMPLETE" for row in primary_rows),
        "required": len(primary_rows),
        "issue_count": len(primary_issues),
        "evidence_path": str(args.primary_qc.relative_to(ROOT)),
    }
    gates["SECOND_REVIEW_COMPLETE"] = {
        "status": "PASS" if not second_issues else "BLOCKED",
        "mandatory_records": mandatory_second_count,
        "complete_mandatory_records": sum(
            row.get("record_status") == "COMPLETE" and row.get("second_review_required") == "YES"
            for row in reconciliation_rows
        ),
        "issue_count": len(second_issues),
        "evidence_path": str(args.reconciliation.relative_to(ROOT)),
    }

    blocking = [gate for gate, result in gates.items() if result["status"] != "PASS"]
    result = {
        "verification_version": "pansegdata_t2_formal_gate_verification_v1",
        "status": "READY_FOR_SPLIT_FREEZE" if not blocking else "BLOCKED_PENDING_TEAM_SIGN_OFF",
        "gate_statuses": gates,
        "blocking_gates": blocking,
        "primary_disposition_counts": dict(Counter(row.get("final_disposition") or "PENDING" for row in primary_rows)),
        "raw_data_modified": False,
        "note": "Passing this verifier authorises split generation/review, not formal preprocessing completion.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if not blocking else 2


if __name__ == "__main__":
    raise SystemExit(main())
