#!/usr/bin/env python3
"""Generate read-only MSD Task07 source and pre-freeze eligibility manifests.

DATA-PIPELINE SUMMARY
=====================
This script turns the existing immutable MSD Task07 audit evidence into two
derived control artifacts:

* ``source_manifest.csv``: one traceable record for every audited image-mask
  pair, including source hashes, geometry, labels, and readable-file status;
* ``eligibility_manifest_pre_freeze_v1.csv``: one conservative disposition for
  every source case, including audit flags, human-QC evidence, and duplicate
  grouping.

It never changes ``data/raw`` and it deliberately DOES NOT freeze membership,
choose the tumour mapping, or choose a policy for pancreas_290/pancreas_291.
Those decisions require approved scientific evidence. Consequently the
``included_primary`` column is left blank until the global gates are closed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# DATA-01/PHASE A: stable source-manifest fields and audit integrity rules
# ---------------------------------------------------------------------------
DATASET_ID = "MSD_Task07"
MODALITY = "CT"
SOURCE_MANIFEST_FIELDS = [
    "case_id", "dataset", "modality", "source_image_path", "source_mask_path",
    "image_sha256", "mask_sha256", "image_file_size_bytes", "mask_file_size_bytes",
    "image_shape_xyz", "mask_shape_xyz", "image_dtype", "mask_dtype", "spacing_mm_xyz", "image_axis_codes",
    "mask_axis_codes", "image_affine", "mask_affine", "raw_label_ids",
    "readability_status", "audit_issues", "duplicate_image_group_id",
]
ELIGIBILITY_FIELDS = [
    "case_id", "dataset", "modality", "included_primary", "eligibility_status",
    "automated_integrity_status", "flags", "duplicate_image_group_id",
    "exclusion_reason", "review_required", "reviewer", "review_date",
    "qc_verdict", "qc_evidence_paths", "target_mapping_version", "image_sha256",
    "mask_sha256", "audit_version", "manifest_version", "decision_note",
]

# These are evidence of a broken supervision contract if confirmed by the
# audit—not descriptive difficulty such as anisotropy or tumour burden.
INTEGRITY_BLOCKING_FLAGS = {
    "shape_mismatch", "affine_mismatch", "invalid_label_ids", "empty_pancreas",
    "unreadable_nifti", "missing_mask", "missing_image", "wrong_pairing",
}


def _serialise(value: Any) -> str:
    """Keep CSV values deterministic while preserving lists/dictionaries."""
    return json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else str(value if value is not None else "")


def _relative_or_original(path: str, dataset_root: Path | None) -> str:
    """Prefer stable raw-root-relative paths; do not rename or move sources."""
    candidate = Path(path)
    if dataset_root is not None:
        try:
            return str(candidate.resolve().relative_to(dataset_root.resolve()))
        except ValueError:
            pass
    return str(candidate)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_json(value: str, field: str, case_id: str) -> Any:
    try:
        return json.loads(value) if value else []
    except json.JSONDecodeError as exc:
        raise ValueError(f"{case_id} has invalid JSON in {field}") from exc


def _case_rows(metadata: list[dict[str, str]], dataset_root: Path | None) -> list[dict[str, str]]:
    """Build one source row per audited case and reject incomplete accounting."""
    ids = [row.get("case_id", "") for row in metadata]
    if not ids or not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Audit metadata must contain unique, non-empty case_id values")

    required = {
        "image_path", "mask_path", "image_sha256", "mask_sha256",
        "image_shape_xyz", "mask_shape_xyz", "image_dtype", "mask_dtype",
        "spacing_mm_xyz", "label_ids", "issues",
    }
    missing = sorted(row["case_id"] for row in metadata if required - set(row))
    if missing:
        raise ValueError(f"Audit metadata lacks required columns for: {missing}")

    result = []
    for row in sorted(metadata, key=lambda item: item["case_id"]):
        image, mask = Path(row["image_path"]), Path(row["mask_path"])
        # ``MISSING_ON_DISK`` is an auditable finding, not a deletion request.
        readable = "READABLE" if image.is_file() and mask.is_file() else "MISSING_ON_DISK"
        result.append({
            "case_id": row["case_id"], "dataset": DATASET_ID, "modality": MODALITY,
            "source_image_path": _relative_or_original(row["image_path"], dataset_root),
            "source_mask_path": _relative_or_original(row["mask_path"], dataset_root),
            "image_sha256": row["image_sha256"], "mask_sha256": row["mask_sha256"],
            "image_file_size_bytes": str(image.stat().st_size) if image.is_file() else "",
            "mask_file_size_bytes": str(mask.stat().st_size) if mask.is_file() else "",
            "image_shape_xyz": row["image_shape_xyz"], "mask_shape_xyz": row["mask_shape_xyz"],
            "image_dtype": row["image_dtype"], "mask_dtype": row["mask_dtype"],
            "spacing_mm_xyz": row["spacing_mm_xyz"], "image_axis_codes": row.get("image_axis_codes", ""),
            "mask_axis_codes": row.get("mask_axis_codes", ""), "image_affine": row.get("image_affine", ""),
            "mask_affine": row.get("mask_affine", ""), "raw_label_ids": row["label_ids"],
            "readability_status": readable, "audit_issues": row["issues"],
            "duplicate_image_group_id": row.get("duplicate_image_group_id", ""),
        })
    return result


# ---------------------------------------------------------------------------
# DATA-01/PHASE G: conservative, human-review-aware eligibility interpretation
# ---------------------------------------------------------------------------
def _qc_by_case(qc_rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    indexed: dict[str, list[dict[str, str]]] = {}
    for row in qc_rows:
        case_id = row.get("case_id", "")
        if not case_id:
            raise ValueError("QC ledger contains a blank case_id")
        indexed.setdefault(case_id, []).append(row)
    return indexed


def _eligibility_row(source: dict[str, str], qc_rows: list[dict[str, str]], *, audit_version: str, manifest_version: str) -> dict[str, str]:
    """Classify only evidence already in the audit; never clean away difficulty."""
    issues = _parse_json(source["audit_issues"], "audit_issues", source["case_id"])
    blocking = sorted(set(issues) & INTEGRITY_BLOCKING_FLAGS)
    qc_statuses = sorted({row.get("manual_review_status", "PENDING") or "PENDING" for row in qc_rows})
    qc_paths = sorted({row.get("figure_path", "") for row in qc_rows if row.get("figure_path", "")})
    duplicate = source.get("duplicate_image_group_id", "")

    if blocking:
        status, automated = "INVESTIGATE", "AUTOMATED_INTEGRITY_CONCERN"
        reason, review_required = ";".join(blocking), "true"
    elif duplicate:
        # Identical image content with differing annotations cannot be resolved
        # by this generator. The team must approve a policy prospectively.
        status, automated = "INVESTIGATE", "DUPLICATE_POLICY_REQUIRED"
        reason, review_required = "APPROVED_DUPLICATE_POLICY_REQUIRED", "true"
    elif any(value in {"PENDING", "INVESTIGATE", "EXCLUDE_PENDING_CONFIRMATION"} for value in qc_statuses):
        status, automated = "INVESTIGATE", "HUMAN_QC_PENDING_OR_ESCALATED"
        reason, review_required = "HUMAN_QC_NOT_CLOSED", "true"
    elif issues:
        status, automated = "ELIGIBLE_WITH_FLAG", "NO_AUTOMATED_INTEGRITY_FAILURE"
        reason, review_required = "", "false"
    else:
        status, automated = "ELIGIBLE", "NO_AUTOMATED_INTEGRITY_FAILURE"
        reason, review_required = "", "false"

    return {
        "case_id": source["case_id"], "dataset": DATASET_ID, "modality": MODALITY,
        # Blank means *not decided*, never false. This prevents accidental use
        # of a pre-freeze artifact as a training-membership list.
        "included_primary": "", "eligibility_status": status,
        "automated_integrity_status": automated, "flags": _serialise(issues),
        "duplicate_image_group_id": duplicate, "exclusion_reason": reason,
        "review_required": review_required, "reviewer": "", "review_date": "",
        "qc_verdict": _serialise(qc_statuses), "qc_evidence_paths": _serialise(qc_paths),
        "target_mapping_version": "PENDING_APPROVAL", "image_sha256": source["image_sha256"],
        "mask_sha256": source["mask_sha256"], "audit_version": audit_version,
        "manifest_version": manifest_version,
        "decision_note": "Pre-freeze control artifact only; global target, duplicate-policy, and protocol gates remain unresolved.",
    }


def build_artifacts(metadata: list[dict[str, str]], qc_rows: list[dict[str, str]], *, dataset_root: Path | None, audit_version: str, manifest_version: str) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Create source/eligibility tables with complete, deterministic accounting."""
    source = _case_rows(metadata, dataset_root)
    qc = _qc_by_case(qc_rows)
    unknown_qc_case_ids = sorted(set(qc) - {row["case_id"] for row in source})
    if unknown_qc_case_ids:
        raise ValueError(
            "QC ledger references case IDs absent from audit metadata: "
            f"{unknown_qc_case_ids}"
        )
    eligibility = [_eligibility_row(row, qc.get(row["case_id"], []), audit_version=audit_version, manifest_version=manifest_version) for row in source]
    if {row["case_id"] for row in source} != {row["case_id"] for row in eligibility}:
        raise RuntimeError("Eligibility accounting failed: source and eligibility IDs differ")
    summary = {
        "manifest_version": manifest_version, "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_case_count": len(source), "eligibility_case_count": len(eligibility),
        "eligibility_status_counts": dict(sorted(Counter(row["eligibility_status"] for row in eligibility).items())),
        "duplicate_group_count": len({row["duplicate_image_group_id"] for row in eligibility if row["duplicate_image_group_id"]}),
        "primary_membership_status": "BLOCKED_PENDING_GLOBAL_GATES",
        "blockers": ["human QC closure", "approved target mapping", "approved duplicate policy", "approved protocol and frozen split"],
        "raw_data_policy": "read-only; no raw image or mask was changed",
    }
    return source, eligibility, summary


def _write_csv_once(path: Path, rows: list[dict[str, str]], fields: list[str], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --overwrite only for a deliberate regeneration")
    with path.open("w", newline="") as handle:
        # Use LF explicitly so generated reports remain clean in Git diffs on
        # every platform; CSV's default CRLF otherwise appears as whitespace.
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="raise", lineterminator="\n"
        )
        writer.writeheader(); writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=Path("reports/data_audit/msd_task07"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/Task07_Pancreas"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/data_audit/msd_task07"))
    parser.add_argument("--audit-version", default="DATA-01")
    parser.add_argument("--manifest-version", default="msd_task07_eligibility_pre_freeze_v1")
    parser.add_argument("--overwrite", action="store_true", help="Permit deliberate replacement of derived manifests; raw data is never writable.")
    args = parser.parse_args()
    metadata_path, qc_path = args.audit_dir / "case_metadata.csv", args.audit_dir / "qc_manual_review.csv"
    if not metadata_path.is_file() or not qc_path.is_file():
        raise FileNotFoundError("Expected case_metadata.csv and qc_manual_review.csv from the read-only audit")
    source, eligibility, summary = build_artifacts(_load_csv(metadata_path), _load_csv(qc_path), dataset_root=args.dataset_root, audit_version=args.audit_version, manifest_version=args.manifest_version)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv_once(args.output_dir / "source_manifest.csv", source, SOURCE_MANIFEST_FIELDS, args.overwrite)
    _write_csv_once(args.output_dir / "eligibility_manifest_pre_freeze_v1.csv", eligibility, ELIGIBILITY_FIELDS, args.overwrite)
    summary_path = args.output_dir / "eligibility_manifest_pre_freeze_v1.summary.json"
    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {summary_path}; pass --overwrite only for a deliberate regeneration")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
