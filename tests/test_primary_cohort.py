"""Approval-v1 tests: difficult cases remain; only the duplicate pair is excluded."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pansegai.data.primary_cohort import build_primary_eligibility, build_split_candidate, subgroup_support, validate_split_candidate


ROOT = Path(__file__).resolve().parents[1]


def _csv(path: Path):
    import csv
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_approved_primary_cohort_and_split_candidate_are_complete_and_deterministic():
    if not (Path(__file__).resolve().parents[1] / 'reports/data_audit/msd_task07/case_metadata.csv').exists():
        pytest.skip("Requires a private capstone fixture or operational script")
    audit = ROOT / "reports/data_audit/msd_task07"
    policy = json.loads((ROOT / "configs/data/msd_duplicate_primary_policy_v1.json").read_text())
    targets = json.loads((ROOT / "configs/labels/pansegai_targets.json").read_text())
    metadata, qc = _csv(audit / "case_metadata.csv"), _csv(audit / "qc_manual_review.csv")
    primary = build_primary_eligibility(metadata, qc, policy, targets)
    included = {row["case_id"] for row in primary if row["included_primary"] == "true"}
    assert len(included) == 279
    assert {"pancreas_290", "pancreas_291"}.isdisjoint(included)
    assert {"pancreas_409", "pancreas_415"}.issubset(included)
    first, support = build_split_candidate(primary, metadata)
    second, _ = build_split_candidate(primary, metadata)
    assert first == second
    assert support["missing_primary_covariates"] == 0
    assert {row["split_unit_id"] for row in first} == {f"CASE::{row['case_id']}" for row in first}
    validate_split_candidate(first)
    assert sum(int(row["locked_internal_test"]) for row in subgroup_support(first)) == 56


def test_primary_cohort_requires_the_closed_qc_review_ledger():
    if not (Path(__file__).resolve().parents[1] / 'reports/data_audit/msd_task07/case_metadata.csv').exists():
        pytest.skip("Requires a private capstone fixture or operational script")
    """An omitted, duplicate, or empty QC ledger must never imply approval."""
    audit = ROOT / "reports/data_audit/msd_task07"
    policy = json.loads((ROOT / "configs/data/msd_duplicate_primary_policy_v1.json").read_text())
    targets = json.loads((ROOT / "configs/labels/pansegai_targets.json").read_text())
    metadata, qc = _csv(audit / "case_metadata.csv"), _csv(audit / "qc_manual_review.csv")

    with pytest.raises(ValueError, match="QC ledger is incomplete"):
        build_primary_eligibility(metadata, [], policy, targets)
    with pytest.raises(ValueError, match="QC ledger is incomplete"):
        build_primary_eligibility(metadata, qc[1:], policy, targets)
    with pytest.raises(ValueError, match="duplicate case IDs"):
        build_primary_eligibility(metadata, qc + [qc[0]], policy, targets)
