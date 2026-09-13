"""Approval-v1 tests: difficult cases remain; only the duplicate pair is excluded."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pansegai.data.primary_cohort import (
    FROZEN_SPLIT_STATUS,
    FROZEN_SPLIT_VERSION,
    build_primary_eligibility,
    build_split_candidate,
    subgroup_support,
    validate_frozen_split,
    validate_split_candidate,
)


ROOT = Path(__file__).resolve().parents[1]


def _csv(path: Path):
    import csv
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_approved_primary_cohort_and_split_candidate_are_complete_and_deterministic():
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


def test_frozen_split_preserves_the_reviewed_candidate_exactly():
    """SCRUM-66: freezing changes status/version only, never cohort membership."""
    candidate = _csv(ROOT / "reports/experimental_protocol/msd_task07_ct_split_candidate_v1/manifest.csv")
    frozen = _csv(ROOT / "reports/experimental_protocol/msd_task07_ct_split_frozen_v1/manifest.csv")
    validate_split_candidate(candidate)
    validate_frozen_split(frozen)
    assert {row["manifest_version"] for row in frozen} == {FROZEN_SPLIT_VERSION}
    assert {row["manifest_status"] for row in frozen} == {FROZEN_SPLIT_STATUS}
    candidate_projection = [
        {**row, "manifest_version": FROZEN_SPLIT_VERSION, "manifest_status": FROZEN_SPLIT_STATUS}
        for row in candidate
    ]
    assert frozen == candidate_projection
