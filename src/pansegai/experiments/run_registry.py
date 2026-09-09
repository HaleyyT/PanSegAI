"""Validate reproducible experiment-run and protocol-deviation records.

SCRUM-97 SUMMARY
================
Formal CT evidence must be traceable to a code revision, frozen data contract,
runtime recipe, named-case manifest, and evaluator output.  This module validates
the lightweight CSV registry used for that evidence.  It deliberately does not
create model results, grant access to locked tests, or upgrade exploratory runs
to formal evidence.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# SCRUM-97: versioned run-registry contract
# ---------------------------------------------------------------------------
RUN_STATUSES = {
    "EXPLORATORY",
    "FAILED",
    "FORMAL_DEVELOPMENT_OOF",
    "LOCKED_INTERNAL_FINAL",
    "LOCKED_EXTERNAL_FINAL",
}
FORMAL_STATUSES = {
    "FORMAL_DEVELOPMENT_OOF",
    "LOCKED_INTERNAL_FINAL",
    "LOCKED_EXTERNAL_FINAL",
}
REGISTRY_FIELDS = (
    "run_id", "date", "owner", "purpose", "status", "model_backend",
    "model_version", "git_commit", "environment", "hardware_runtime", "seed",
    "data_manifest_version", "case_manifest_path", "target_mapping_version",
    "duplicate_policy_version", "preprocessing_version", "prediction_path",
    "evaluation_command", "evaluator_version", "evaluation_artifact_path",
    "deviation_id", "notes",
)
FORMAL_REQUIRED_FIELDS = {
    "run_id", "date", "owner", "purpose", "model_backend", "model_version",
    "git_commit", "environment", "hardware_runtime", "seed",
    "data_manifest_version", "case_manifest_path", "target_mapping_version",
    "duplicate_policy_version", "preprocessing_version", "prediction_path",
    "evaluation_command", "evaluator_version", "evaluation_artifact_path",
}
DEVIATION_FIELDS = (
    "deviation_id", "date", "actor", "affected_cases_or_runs", "reason",
    "approval", "locked_data_exposed", "interpretive_impact", "status", "notes",
)
DEVIATION_STATUSES = {"OPEN", "APPROVED", "REJECTED", "CLOSED"}


def _text(row: dict[str, Any], field: str) -> str:
    """Read a CSV-like field as stripped text without coercing scientific values."""
    return str(row.get(field, "")).strip()


def _unsafe_raw_path(value: str) -> bool:
    """Reject registry artefact links that point at immutable raw-data locations."""
    normalised = value.replace("\\", "/").lower()
    return "/data/raw/" in normalised or normalised.startswith("data/raw/")


def validate_run_registry(rows: Iterable[dict[str, Any]]) -> list[str]:
    """Return all run-registry problems; formal rows fail closed on missing evidence.

    Exploratory and failed runs may retain unavailable fields, because forcing a
    complete record after a failed job would encourage fabricated provenance.  A
    formal row, however, requires every field needed to reproduce or audit it.
    """
    entries = [dict(row) for row in rows]
    issues: list[str] = []
    run_ids = [_text(row, "run_id") for row in entries]
    duplicate_ids = sorted(run_id for run_id, count in Counter(run_ids).items() if run_id and count > 1)
    if duplicate_ids:
        issues.append(f"Duplicate run_id values are not permitted: {duplicate_ids}.")

    for index, row in enumerate(entries, start=2):
        run_id, status = _text(row, "run_id"), _text(row, "status")
        label = run_id or f"CSV row {index}"
        if not run_id:
            issues.append(f"{label} requires a non-empty run_id.")
        if status not in RUN_STATUSES:
            issues.append(f"{label} has unsupported status {status!r}.")
            continue
        if status in FORMAL_STATUSES:
            missing = sorted(field for field in FORMAL_REQUIRED_FIELDS if not _text(row, field))
            if missing:
                issues.append(f"{label} is formal but lacks required provenance: {', '.join(missing)}.")
        # Raw inputs belong in immutable audit manifests, not output-artifact links.
        for field in ("case_manifest_path", "prediction_path", "evaluation_artifact_path"):
            if _unsafe_raw_path(_text(row, field)):
                issues.append(f"{label} links {field} to protected raw data.")
        if status == "FORMAL_DEVELOPMENT_OOF" and "oof" not in _text(row, "purpose").lower():
            issues.append(f"{label} is FORMAL_DEVELOPMENT_OOF but purpose does not state OOF/development use.")
    return issues


# ---------------------------------------------------------------------------
# SCRUM-97: protocol-deviation records that cannot silently rewrite a freeze
# ---------------------------------------------------------------------------
def validate_deviation_log(rows: Iterable[dict[str, Any]]) -> list[str]:
    """Return deviation-log problems while allowing an intentionally empty log."""
    entries = [dict(row) for row in rows]
    issues: list[str] = []
    ids = [_text(row, "deviation_id") for row in entries]
    duplicate_ids = sorted(value for value, count in Counter(ids).items() if value and count > 1)
    if duplicate_ids:
        issues.append(f"Duplicate deviation_id values are not permitted: {duplicate_ids}.")
    for index, row in enumerate(entries, start=2):
        deviation_id, status = _text(row, "deviation_id"), _text(row, "status")
        label = deviation_id or f"CSV row {index}"
        if not deviation_id:
            issues.append(f"{label} requires a non-empty deviation_id.")
        if status not in DEVIATION_STATUSES:
            issues.append(f"{label} has unsupported deviation status {status!r}.")
        missing = sorted(field for field in DEVIATION_FIELDS if field not in {"notes"} and not _text(row, field))
        if missing:
            issues.append(f"{label} lacks required deviation provenance: {', '.join(missing)}.")
        exposure = _text(row, "locked_data_exposed").upper()
        if exposure not in {"YES", "NO"}:
            issues.append(f"{label} must record locked_data_exposed as YES or NO.")
        if exposure == "YES" and "stop tuning" not in _text(row, "interpretive_impact").lower():
            issues.append(f"{label} exposes locked data but does not explicitly stop tuning.")
    return issues
