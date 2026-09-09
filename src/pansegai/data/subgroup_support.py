"""Audit-defined subgroup support diagnostics for provisional split review.

SCRUM-88 SUMMARY
================
This module compares the pre-specified 20% and 25% internal-test candidates
without observing any model outcome. It reports subgroup support by independent
split unit in the locked test and each development validation fold, and marks
under-supported groups as descriptive rather than manufacturing balance after
seeing performance. It does not freeze a split or create head/body/tail labels.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from pansegai.data.splits import build_provisional_manifest, split_unit_id


# ---------------------------------------------------------------------------
# SCRUM-88: operational definitions approved before outcome-based analysis
# ---------------------------------------------------------------------------
OPERATORS = {">", ">=", "<", "<="}


def _number(row: dict[str, Any], field: str) -> float:
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{row.get('case_id', '<unknown>')} has invalid subgroup field {field!r}") from exc


def _matches(row: dict[str, Any], definition: dict[str, Any]) -> bool:
    """Evaluate a single transparent numeric subgroup predicate."""
    field, operator, threshold = definition.get("field"), definition.get("operator"), definition.get("threshold")
    if operator not in OPERATORS:
        raise ValueError(f"Unsupported subgroup operator {operator!r}")
    value = _number(row, str(field)); limit = float(threshold)
    return {">": value > limit, ">=": value >= limit, "<": value < limit, "<=": value <= limit}[operator]


def validate_subgroup_definitions(config: dict[str, Any]) -> list[str]:
    """Return definition errors before any split or model result is inspected."""
    issues: list[str] = []
    definitions = config.get("definitions", [])
    identifiers = [str(item.get("id", "")) for item in definitions if isinstance(item, dict)]
    if not definitions or len(identifiers) != len(set(identifiers)) or not all(identifiers):
        issues.append("Subgroup definitions require unique, non-empty identifiers.")
    for definition in definitions:
        if not isinstance(definition, dict):
            issues.append("Every subgroup definition must be an object.")
            continue
        if not definition.get("field") or definition.get("operator") not in OPERATORS:
            issues.append(f"Subgroup {definition.get('id', '<unknown>')} has no valid numeric rule.")
        try:
            float(definition.get("threshold"))
        except (TypeError, ValueError):
            issues.append(f"Subgroup {definition.get('id', '<unknown>')} has no numeric threshold.")
        if not definition.get("rationale"):
            issues.append(f"Subgroup {definition.get('id', '<unknown>')} requires an a-priori rationale.")
    if int(config.get("minimum_independent_units_per_partition", 0)) < 1:
        issues.append("Minimum independent-unit support must be at least one.")
    return issues


def _partition_units(manifest: Iterable[dict[str, Any]], definition: dict[str, Any], records_by_case: dict[str, dict[str, Any]]) -> dict[str, set[str]]:
    """Collect matching independent units by locked role or validation fold.

    A duplicate unit is counted once. If either member matches a subgroup due to
    differing labels, the unit is conservatively represented in that subgroup.
    """
    buckets: dict[str, set[str]] = defaultdict(set)
    for row in manifest:
        source = records_by_case[str(row["case_id"])]
        if not _matches(source, definition):
            continue
        bucket = "internal_test" if row["role"] == "internal_test" else f"validation_fold_{row['cv_fold']}"
        buckets[bucket].add(str(row["split_unit_id"]))
    return buckets


def subgroup_support_diagnostics(
    records: Iterable[dict[str, Any]], definitions_config: dict[str, Any], *,
    locked_test_fraction: float, seed: int, development_folds: int = 3,
    target_mapping_version: str = "UNAPPROVED",
) -> dict[str, Any]:
    """Produce outcome-independent support diagnostics for one holdout candidate."""
    issues = validate_subgroup_definitions(definitions_config)
    if issues:
        raise ValueError("Invalid subgroup definitions: " + " ".join(issues))
    source_rows = [dict(row) for row in records]
    records_by_case = {str(row["case_id"]): row for row in source_rows}
    manifest = build_provisional_manifest(
        source_rows, seed=seed, locked_test_fraction=locked_test_fraction,
        development_folds=development_folds, target_mapping_version=target_mapping_version,
    )
    all_units = {split_unit_id(row) for row in source_rows}
    minimum = int(definitions_config["minimum_independent_units_per_partition"])
    per_subgroup: dict[str, Any] = {}
    required_partitions = {"internal_test", *(f"validation_fold_{index}" for index in range(development_folds))}
    for definition in definitions_config["definitions"]:
        matching_units = {split_unit_id(row) for row in source_rows if _matches(row, definition)}
        partitioned = _partition_units(manifest, definition, records_by_case)
        counts = {partition: len(partitioned.get(partition, set())) for partition in sorted(required_partitions)}
        if not matching_units or matching_units == all_units:
            support_status = "NON_DISCRIMINATING"
        elif min(counts.values()) < minimum:
            support_status = "DESCRIPTIVE_ONLY_UNDER_SUPPORTED"
        else:
            support_status = "SUPPORTED_FOR_PROSPECTIVE_SUBGROUP_SUMMARY"
        per_subgroup[str(definition["id"])] = {
            "definition": definition,
            "matching_independent_split_units": len(matching_units),
            "total_independent_split_units": len(all_units),
            "partition_independent_unit_counts": counts,
            "minimum_required_per_partition": minimum,
            "support_status": support_status,
        }
    return {
        "review_status": "PROVISIONAL_SUBGROUP_FEASIBILITY_ONLY",
        "seed": seed,
        "locked_test_fraction": locked_test_fraction,
        "development_folds": development_folds,
        "target_mapping_version": target_mapping_version,
        "subgroups": per_subgroup,
        "rule": "Definitions and support thresholds are outcome-independent; no model prediction is read.",
    }


def compare_holdout_candidates(
    records: Iterable[dict[str, Any]], definitions_config: dict[str, Any], *,
    seed: int, development_folds: int = 3, target_mapping_version: str = "UNAPPROVED",
) -> dict[str, Any]:
    """Compare the pre-specified 20% and 25% candidates without freezing either."""
    source_rows = [dict(row) for row in records]
    candidates = {
        label: subgroup_support_diagnostics(
            source_rows, definitions_config, locked_test_fraction=fraction, seed=seed,
            development_folds=development_folds, target_mapping_version=target_mapping_version,
        )
        for label, fraction in (("locked_test_20_percent", 0.20), ("locked_test_25_percent", 0.25))
    }
    return {
        "review_version": str(definitions_config.get("version", "unknown")),
        "review_status": "PROVISIONAL_NOT_A_SPLIT_FREEZE",
        "candidates": candidates,
        "decision_rule": (
            "Select only after reviewing support, development capacity, duplicate policy, target approval, "
            "human QC, and independent methodology review. Do not use model outcomes to select a fraction."
        ),
    }
