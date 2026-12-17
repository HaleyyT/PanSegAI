"""Approved MRI eligibility, deterministic splits and portable package integrity.

Policy lives in versioned JSON, assignments live in a frozen manifest, and the
notebook enforces both. Screening adoption is not clinical annotation approval.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty manifest")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique(root: Path, name: str) -> Path:
    matches = sorted(root.rglob(name))
    if len(matches) != 1:
        raise ValueError(f"Attach exactly one {name}; found {len(matches)}")
    return matches[0]


def checked_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe package member: {relative}")
    return path


def seal(folder: Path, index_name: str = "integrity.json") -> dict[str, str]:
    """Inventory every payload file; later reject missing, altered or extra files."""
    hashes = {str(p.relative_to(folder)): file_hash(p)
              for p in sorted(folder.rglob("*")) if p.is_file() and p.name != index_name}
    write_json(folder / index_name, hashes)
    return hashes


def verify_seal(folder: Path, index_name: str = "integrity.json") -> None:
    expected = json.loads((folder / index_name).read_text())
    observed = {str(p.relative_to(folder)) for p in folder.rglob("*")
                if p.is_file() and p.name != index_name}
    if observed != set(expected):
        raise ValueError("Package inventory mismatch (missing or unexpected files)")
    for relative, digest in expected.items():
        if file_hash(checked_path(folder, relative)) != digest:
            raise ValueError(f"Package hash mismatch: {relative}")


def select_cohort(audit: list[dict], screening: list[dict], identity: dict) -> tuple[list[dict], list[dict]]:
    """Retain supported centres and difficult scans; exclude invalid/duplicate pairs.

    The four missing-acquisition NYU cases have source-prefix attribution under
    the adopted identity policy. We never infer centre from anatomy or intensity.
    """
    lookup = {r["case_id"]: r for r in screening}
    if len(lookup) != len(screening) or set(lookup) != {r["case_id"] for r in audit}:
        raise ValueError("Audit/screening membership mismatch or duplicate IDs")
    if len({r["case_id"] for r in audit}) != len(audit):
        raise ValueError("Duplicate audit case IDs")
    counts = Counter(r["image_content_sha256"] for r in audit)
    included, excluded = [], []
    for row in sorted(audit, key=lambda r: r["case_id"]):
        review = lookup[row["case_id"]]
        centre = identity["centre_crosswalk"].get(row.get("centre"))
        if not centre:
            centre = identity["centre_crosswalk"].get(row["case_id"].split("_")[0])
        reasons = []
        if not centre:
            reasons.append("UNRESOLVED_CENTRE_PROVENANCE")
        if row.get("duplicate_image_group_id") or counts[row["image_content_sha256"]] > 1:
            reasons.append("EXACT_IMAGE_DUPLICATE")
        if (review["automated_disposition"] not in {"ELIGIBLE", "ELIGIBLE_WITH_FLAG"}
                or row["technical_disposition"] not in {"ELIGIBLE", "ELIGIBLE_WITH_FLAG", "INVESTIGATE"}):
            reasons.append("INELIGIBLE_SCREENING_DISPOSITION")
        # An INVESTIGATE geometry exception is accepted only if explicitly
        # resolved by the adopted screening, never by a generic fallback.
        if row["technical_disposition"] == "INVESTIGATE":
            issues = set(json.loads(row.get("technical_issues", "[]")))
            allowed = {"affine_mismatch"} if row["case_id"] == "NWU_0017" else set()
            if row["case_id"] in identity.get("missing_metadata_policy", {}).get("cases", []):
                allowed.add("metadata_unmatched")
            if not issues or not issues.issubset(allowed):
                reasons.append("UNRESOLVED_TECHNICAL_INVESTIGATION")
        if reasons:
            excluded.append({"case_id": row["case_id"], "reasons": "|".join(reasons),
                             "source_preserved": "YES"})
        else:
            included.append({**row, "canonical_centre": centre,
                             "screening_flags": review["flags"],
                             "adopted_disposition": review["automated_disposition"],
                             "dependency_unit": review["dependency_group_id"]})
    return included, excluded


def assign_groups(rows: list[dict], seed: int, locked_fraction: float) -> list[dict]:
    """Stable SHA ordering avoids dependency on input ordering or RNG versions."""
    if not 0 < locked_fraction < 0.5:
        raise ValueError("Locked fraction must be between zero and 0.5")
    centres, unit_centres = defaultdict(dict), defaultdict(set)
    for row in rows:
        unit = row["dependency_unit"]
        if not unit or unit.upper() in {"UNKNOWN", "NONE"}:
            raise ValueError("Unresolved dependency unit")
        unit_centres[unit].add(row["canonical_centre"])
        centres[row["canonical_centre"]].setdefault(unit, []).append(row)
    if any(len(value) != 1 for value in unit_centres.values()):
        raise ValueError("Dependency group spans centres; adjudicate before stratification")
    result, fold_sizes = [], [0, 0, 0]
    for centre, units in sorted(centres.items()):
        ordered = sorted(units, key=lambda unit: hashlib.sha256(
            f"{seed}|{centre}|{unit}".encode()).hexdigest())
        locked = max(1, int(len(ordered) * locked_fraction + 0.5))
        if len(ordered) - locked < 3:
            raise ValueError(f"Too few independent groups for three folds: {centre}")
        centre_sizes = [0, 0, 0]
        for index, unit in enumerate(ordered):
            fold = "LOCKED"
            if index >= locked:
                chosen = min(range(3), key=lambda f: (centre_sizes[f], fold_sizes[f], f))
                fold = str(chosen)
                centre_sizes[chosen] += len(units[unit])
                fold_sizes[chosen] += len(units[unit])
            result.extend({**row, "dataset_role": "LOCKED_INTERNAL" if fold == "LOCKED" else "DEVELOPMENT",
                           "cv_fold": fold} for row in units[unit])
    return sorted(result, key=lambda r: r["case_id"])


def fold_splits(rows: list[dict]) -> list[dict]:
    development = [r for r in rows if r["dataset_role"] == "DEVELOPMENT"]
    return [{"train": sorted(r["derived_case_id"] for r in development if r["cv_fold"] != str(f)),
             "val": sorted(r["derived_case_id"] for r in development if r["cv_fold"] == str(f))}
            for f in range(3)]
