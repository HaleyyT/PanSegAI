"""Deterministic, group-aware provisional split-manifest utilities.

This module only emits ``PROVISIONAL`` manifests. Freezing requires separate
approval of target semantics, dataset roles, AMOS evidence, and duplicate policy.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

MANIFEST_STATUS = "PROVISIONAL"
MSD_DATASET, MSD_DOMAIN, MSD_MODALITY = "MSD_Task07", "MSKCC", "CT"
DEFAULT_SEED = 20260826


# ---------------------------------------------------------------------------
# EXP-02A: audit-record validation, duplicate grouping, and stratification
# ---------------------------------------------------------------------------
def _number(value: Any, field: str, case_id: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{case_id} has invalid {field}: {value!r}") from exc


def _stable_order(values: Iterable[str], seed: int) -> list[str]:
    return sorted(values, key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest())


def split_unit_id(row: dict[str, Any]) -> str:
    """Return an indivisible unit; exact-image duplicates share one unit."""
    duplicate_group = str(row.get("duplicate_image_group_id", "")).strip()
    return duplicate_group or f"CASE::{row['case_id']}"


def validate_case_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [dict(row) for row in records]
    ids = [str(row.get("case_id", "")) for row in rows]
    duplicate_ids = sorted(key for key, count in Counter(ids).items() if count > 1)
    if not rows or not all(ids) or duplicate_ids:
        raise ValueError(f"Case IDs must be non-empty and unique; duplicates: {duplicate_ids}")
    required = ("dataset", "domain", "modality", "source_hash", "tumour_voxels", "anisotropy", "foreground_volume_cm3")
    missing = [str(row["case_id"]) for row in rows if any(row.get(field) in (None, "") for field in required)]
    if missing:
        raise ValueError(f"Missing split provenance/covariates for: {missing}")
    return rows


def _groups_and_strata(rows: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[split_unit_id(row)].append(row)
    # Rank group-average foreground volumes into three reproducible bins.
    volumes = sorted(
        ((sum(_number(row["foreground_volume_cm3"], "foreground_volume_cm3", str(row["case_id"])) for row in members) / len(members), unit)
        for unit, members in groups.items()
    ))
    volume_bin = {unit: min(2, index * 3 // len(volumes)) for index, (_, unit) in enumerate(volumes)}
    strata = {}
    for unit, members in groups.items():
        tumour = any(_number(row["tumour_voxels"], "tumour_voxels", str(row["case_id"])) > 0 for row in members)
        anisotropy = any(_number(row["anisotropy"], "anisotropy", str(row["case_id"])) > 3.0 for row in members)
        strata[unit] = f"tumour_{int(tumour)}|anisotropy_{int(anisotropy)}|fg_volume_bin_{volume_bin[unit]}"
    return dict(groups), strata


# ---------------------------------------------------------------------------
# EXP-02A: deterministic locked-test allocation and development CV assignment
# ---------------------------------------------------------------------------
def _best_subset(units: Iterable[str], groups: dict[str, list[dict[str, Any]]], target: int, seed: int) -> set[str]:
    """Select whole units with a case count as close as possible to ``target``."""
    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for unit in _stable_order(units, seed):
        weight = len(groups[unit])
        for count, chosen in list(reachable.items())[::-1]:
            reachable.setdefault(count + weight, chosen + (unit,))
    best = min(reachable, key=lambda count: (abs(count - target), count > target, count))
    return set(reachable[best])


def _locked_test_units(groups: dict[str, list[dict[str, Any]]], strata: dict[str, str], fraction: float, seed: int) -> set[str]:
    total = sum(map(len, groups.values()))
    target = round(total * fraction)
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for unit, stratum in strata.items():
        by_stratum[stratum].append(unit)
    weights = {stratum: sum(len(groups[unit]) for unit in units) for stratum, units in by_stratum.items()}
    raw = {stratum: target * weight / total for stratum, weight in weights.items()}
    desired = {stratum: math.floor(value) for stratum, value in raw.items()}
    for stratum in sorted(raw, key=lambda item: (-(raw[item] - desired[item]), item))[:target - sum(desired.values())]:
        desired[stratum] += 1
    selected: set[str] = set()
    for index, stratum in enumerate(sorted(by_stratum)):
        selected.update(_best_subset(by_stratum[stratum], groups, desired[stratum], seed + index))
    # Correct a rare integer mismatch caused by a multi-case duplicate group.
    current = sum(len(groups[unit]) for unit in selected)
    while current != target:
        adding = current < target
        candidates = [unit for unit in groups if (unit not in selected) == adding]
        candidates = [unit for unit in candidates if abs(target - (current + (1 if adding else -1) * len(groups[unit]))) < abs(target - current)]
        if not candidates:
            break
        unit = min(candidates, key=lambda item: (abs(len(groups[item]) - abs(target - current)), item))
        if adding:
            selected.add(unit); current += len(groups[unit])
        else:
            selected.remove(unit); current -= len(groups[unit])
    return selected


def _assign_development_folds(groups: dict[str, list[dict[str, Any]]], strata: dict[str, str], units: Iterable[str], folds: int, seed: int) -> dict[str, int]:
    if folds < 2:
        raise ValueError("development_folds must be at least 2")
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for unit in units:
        by_stratum[strata[unit]].append(unit)
    result: dict[str, int] = {}; total = [0] * folds; stratum_total: dict[str, list[int]] = defaultdict(lambda: [0] * folds)
    for stratum in sorted(by_stratum):
        for unit in _stable_order(by_stratum[stratum], seed):
            fold = min(range(folds), key=lambda candidate: (stratum_total[stratum][candidate], total[candidate], candidate))
            result[unit] = fold
            weight = len(groups[unit]); stratum_total[stratum][fold] += weight; total[fold] += weight
    return result


# ---------------------------------------------------------------------------
# EXP-02A: provisional-manifest generation and leakage-safe validation
# ---------------------------------------------------------------------------
def build_provisional_manifest(records: Iterable[dict[str, Any]], *, seed: int = DEFAULT_SEED, locked_test_fraction: float = 0.2, development_folds: int = 3, target_mapping_version: str = "UNAPPROVED") -> list[dict[str, str]]:
    """Build a 20%-locked-test, three-fold-development MSD CT manifest.

    Each development row's ``cv_fold`` identifies the fold in which it serves as
    validation. For all other development folds it is training data.
    """
    if not 0 < locked_test_fraction < 1:
        raise ValueError("locked_test_fraction must be between 0 and 1")
    if not target_mapping_version:
        raise ValueError("target_mapping_version is required")
    rows = validate_case_records(records)
    groups, strata = _groups_and_strata(rows)
    internal_test = _locked_test_units(groups, strata, locked_test_fraction, seed)
    fold_by_unit = _assign_development_folds(groups, strata, set(groups) - internal_test, development_folds, seed)
    manifest = []
    for row in sorted(rows, key=lambda item: str(item["case_id"])):
        unit = split_unit_id(row); role = "internal_test" if unit in internal_test else "development"
        manifest.append({
            "case_id": str(row["case_id"]), "dataset": str(row["dataset"]), "domain": str(row["domain"]), "modality": str(row["modality"]),
            "role": role, "split_unit_id": unit, "duplicate_image_group_id": str(row.get("duplicate_image_group_id", "")),
            "cv_fold": "" if role == "internal_test" else str(fold_by_unit[unit]), "stratum": strata[unit], "seed": str(seed),
            "source_hash": str(row["source_hash"]), "mask_hash": str(row.get("mask_hash", "")),
            "target_mapping_version": target_mapping_version, "manifest_status": MANIFEST_STATUS,
        })
    validate_provisional_manifest(manifest, expected_case_ids={str(row["case_id"]) for row in rows}, development_folds=development_folds)
    return manifest


def validate_provisional_manifest(manifest: Iterable[dict[str, Any]], *, expected_case_ids: set[str] | None = None, development_folds: int = 3) -> None:
    """Fail on missing cases, external cases, group leakage, or missing provenance."""
    rows = [dict(row) for row in manifest]
    ids = [str(row.get("case_id", "")) for row in rows]
    duplicates = sorted(case_id for case_id, count in Counter(ids).items() if count > 1)
    if not rows or not all(ids) or duplicates:
        raise ValueError(f"Manifest case IDs must be non-empty and unique; duplicates: {duplicates}")
    if expected_case_ids is not None and set(ids) != expected_case_ids:
        raise ValueError("Manifest does not account for exactly the expected cases")
    units: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("dataset") != MSD_DATASET or row.get("modality") != MSD_MODALITY:
            raise ValueError("Provisional manifest must contain only MSD CT cases")
        if row.get("manifest_status") != MANIFEST_STATUS or not row.get("source_hash") or not row.get("target_mapping_version"):
            raise ValueError(f"Missing or non-provisional provenance for {row['case_id']}")
        role = row.get("role")
        if role not in {"development", "internal_test"}:
            raise ValueError(f"Invalid role for {row['case_id']}: {role}")
        if role == "development":
            try: fold = int(str(row.get("cv_fold", "")))
            except ValueError as exc: raise ValueError(f"Development case lacks cv_fold: {row['case_id']}") from exc
            if fold not in range(development_folds): raise ValueError(f"Invalid cv_fold for {row['case_id']}: {fold}")
        elif row.get("cv_fold", ""):
            raise ValueError(f"Internal test case appears in development CV: {row['case_id']}")
        if not row.get("split_unit_id"):
            raise ValueError(f"Missing split_unit_id for {row['case_id']}")
        units[str(row["split_unit_id"])].append(row)
    for unit, members in units.items():
        if len({row["role"] for row in members}) != 1 or len({row.get("cv_fold", "") for row in members}) != 1:
            raise ValueError(f"Leakage: split unit {unit} crosses locked role or CV fold")


def assert_no_split_leakage(manifest: Iterable[dict[str, Any]]) -> None:
    """Compatibility name for EXP-02's full group-aware leakage validation."""
    validate_provisional_manifest(manifest)


def audit_records_from_csv(path: str | Path) -> list[dict[str, str]]:
    """Load regenerated MSD audit metadata without reading or changing raw data."""
    with Path(path).open(newline="") as handle:
        source = list(csv.DictReader(handle))
    return [{
        "case_id": row["case_id"], "dataset": MSD_DATASET, "domain": MSD_DOMAIN, "modality": MSD_MODALITY,
        "duplicate_image_group_id": row.get("duplicate_image_group_id", ""), "source_hash": row["image_sha256"], "mask_hash": row["mask_sha256"],
        # Preserve audited covariates needed by the pre-specified subgroup review.
        # These extras do not alter split allocation unless an approved future
        # split policy explicitly adopts them.
        "tumour_voxels": row["tumour_voxels"], "tumour_volume_cm3": row["tumour_volume_cm3"],
        "anisotropy": row["anisotropy"], "foreground_volume_cm3": row["foreground_volume_cm3"],
        "slice_count": row["slice_count"],
    } for row in source]


# ---------------------------------------------------------------------------
# EXP-02A: balance diagnostics and canonical manifest artefacts
# ---------------------------------------------------------------------------
def manifest_diagnostics(manifest: Iterable[dict[str, Any]], *, development_folds: int = 3) -> dict[str, Any]:
    rows = [dict(row) for row in manifest]; validate_provisional_manifest(rows, development_folds=development_folds)
    duplicates: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row["duplicate_image_group_id"]: duplicates[row["split_unit_id"]].append(row["case_id"])
    return {
        "manifest_status": MANIFEST_STATUS, "case_count": len(rows), "split_unit_count": len({row["split_unit_id"] for row in rows}),
        "role_case_counts": dict(Counter(row["role"] for row in rows)),
        "locked_internal_test_fraction": sum(row["role"] == "internal_test" for row in rows) / len(rows),
        "development_cv_fold_case_counts": {str(fold): sum(row.get("cv_fold") == str(fold) for row in rows) for fold in range(development_folds)},
        "stratum_role_case_counts": {stratum: dict(Counter(row["role"] for row in rows if row["stratum"] == stratum)) for stratum in sorted({row["stratum"] for row in rows})},
        "duplicate_image_groups": dict(sorted(duplicates.items())), "leakage_checks": "PASS",
    }


def write_manifest(manifest: Iterable[dict[str, Any]], csv_path: str | Path, json_path: str | Path, diagnostics_path: str | Path) -> None:
    rows = [dict(row) for row in manifest]; diagnostics = manifest_diagnostics(rows)
    for path in map(Path, (csv_path, json_path, diagnostics_path)): path.parent.mkdir(parents=True, exist_ok=True)
    with Path(csv_path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    Path(json_path).write_text(json.dumps(rows, indent=2) + "\n")
    Path(diagnostics_path).write_text(json.dumps(diagnostics, indent=2) + "\n")
