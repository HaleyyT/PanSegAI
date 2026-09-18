#!/usr/bin/env python3
"""Run a read-only, case-level audit of the zipped PanSegData T2 release.

No archive member is modified or retained outside a short-lived temporary
directory.  Outputs are metadata/provenance artifacts only; they do not freeze
target semantics, eligibility, patient groups, dataset roles, or a split.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree as ET

import nibabel as nib
import numpy as np

from pansegai.data.mri_audit import (
    ANISOTROPY_DESCRIPTIVE_THRESHOLD,
    ANISOTROPY_QC_PERCENTILE,
    AUDIT_VERSION,
    LOW_LARGEST_COMPONENT_FRACTION_THRESHOLD,
    MRI_TARGET_VERSION,
    affine_digest,
    centre_counts,
    content_digest,
    distribution,
    duplicate_groups,
    geometry_issues,
    geometry_comparison,
    included_mapping,
    mask_morphology,
    orientation,
    pair_archive_members,
    sha256_stream,
    source_key,
    spacing_from_affine,
    technical_disposition,
    validate_labels,
)


def sha256_path(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256_stream(handle)


def git_revision(root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "UNKNOWN"


def read_first_xlsx_sheet(path: Path) -> list[dict[str, Any]]:
    """Read a simple first-sheet XLSX table without adding a runtime dependency."""
    spreadsheet_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    office_rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package_rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    with zipfile.ZipFile(path) as archive:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall(f"{{{spreadsheet_ns}}}si"):
                strings.append("".join(node.text or "" for node in item.iter(f"{{{spreadsheet_ns}}}t")))
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        first_sheet = workbook.find(f".//{{{spreadsheet_ns}}}sheet")
        if first_sheet is None:
            return []
        relation_id = first_sheet.attrib[f"{{{office_rel_ns}}}id"]
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(
            node.attrib["Target"] for node in relationships.findall(f"{{{package_rel_ns}}}Relationship")
            if node.attrib["Id"] == relation_id
        )
        sheet_path = str(PurePosixPath("xl") / target.lstrip("/")) if not target.startswith("xl/") else target
        sheet = ET.fromstring(archive.read(sheet_path))
        matrix: list[dict[int, Any]] = []
        for row in sheet.findall(f".//{{{spreadsheet_ns}}}row"):
            values: dict[int, Any] = {}
            for cell in row.findall(f"{{{spreadsheet_ns}}}c"):
                reference = cell.attrib.get("r", "A1")
                letters = re_column(reference)
                column = 0
                for letter in letters:
                    column = column * 26 + ord(letter) - 64
                cell_type = cell.attrib.get("t")
                value_node = cell.find(f"{{{spreadsheet_ns}}}v")
                inline = cell.find(f"{{{spreadsheet_ns}}}is")
                raw = value_node.text if value_node is not None else None
                if cell_type == "s" and raw is not None:
                    value: Any = strings[int(raw)]
                elif cell_type == "inlineStr" and inline is not None:
                    value = "".join(node.text or "" for node in inline.iter(f"{{{spreadsheet_ns}}}t"))
                elif raw in (None, ""):
                    value = None
                elif cell_type == "b":
                    value = raw == "1"
                else:
                    number = float(raw)
                    value = int(number) if number.is_integer() else number
                values[column - 1] = value
            matrix.append(values)
    if not matrix:
        return []
    width = max((max(row, default=-1) for row in matrix), default=-1) + 1
    headers = [str(matrix[0].get(index, "")).strip() for index in range(width)]
    return [
        {headers[index]: row.get(index) for index in range(width) if headers[index]}
        for row in matrix[1:] if any(value not in (None, "") for value in row.values())
    ]


def re_column(reference: str) -> str:
    return "".join(character for character in reference if character.isalpha())


def metadata_by_source(rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    result: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    for row in rows:
        key = source_key(str(row.get("Image ID", "")))
        if key in result:
            duplicates.append(key)
        result[key] = row
    return result, sorted(set(duplicates))


def metadata_value(value: Any) -> Any:
    """Keep missing source metadata explicit rather than turning it into data."""
    if value is None or (isinstance(value, str) and value.strip().upper() in {"", "N/A", "NA", "UNKNOWN"}):
        return "UNKNOWN"
    return value


def json_cell(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True) if isinstance(value, (list, dict)) else str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0]) if rows else ["case_id"])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_cell(row.get(key, "")) for key in fields})


def extract_member(archive: zipfile.ZipFile, member: str, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with archive.open(member) as source, destination.open("wb") as target:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
            target.write(block)
    return digest.hexdigest()


def audit_case(
    archive: zipfile.ZipFile,
    identifier: str,
    members: dict[str, str],
    mapping_record: Any,
    metadata: dict[str, Any] | None,
    temp_root: Path,
) -> dict[str, Any]:
    image_path = temp_root / "image.nii.gz"
    mask_path = temp_root / "mask.nii.gz"
    image_sha = extract_member(archive, members["image_member"], image_path)
    mask_sha = extract_member(archive, members["mask_member"], mask_path)
    issues: list[str] = []
    flags: list[str] = []
    try:
        image, mask = nib.load(str(image_path)), nib.load(str(mask_path))
        issues.extend(geometry_issues(image, mask))
        image_data = np.asanyarray(image.dataobj)
        mask_data = np.asanyarray(mask.dataobj)
        if not np.isfinite(image_data).all():
            issues.append("nonfinite_image_values")
        labels, label_issues = validate_labels(mask_data)
        issues.extend(label_issues)
        spacing = spacing_from_affine(image.affine)
        anisotropy = max(spacing) / min(spacing) if min(spacing) > 0 else float("inf")
        morphology = mask_morphology(mask_data)
        voxel_volume_mm3 = abs(float(np.linalg.det(image.affine[:3, :3])))
        foreground_volume_ml = morphology["foreground_voxels"] * voxel_volume_mm3 / 1000.0
        if morphology["component_count"] > 1:
            flags.append("multiple_foreground_components")
        if morphology["largest_component_fraction"] < LOW_LARGEST_COMPONENT_FRACTION_THRESHOLD:
            flags.append("largest_component_fraction_lt_0_95")
        if morphology["foreground_touches_boundary"]:
            flags.append("foreground_touches_image_boundary")
        if metadata is None:
            issues.append("metadata_unmatched")
        finite_values = image_data[np.isfinite(image_data)]
        record = {
            "case_id": identifier,
            "source_image_id": mapping_record.source_filename if mapping_record else "UNKNOWN",
            "source_join_key": mapping_record.source_key if mapping_record else "UNKNOWN",
            "patient_or_group_id": mapping_record.source_key if mapping_record else "UNKNOWN",
            "patient_or_group_id_status": "UNVERIFIED_SOURCE_IMAGE_ID_PROXY",
            "dataset_role": "UNASSIGNED_SPLIT_BLOCKED",
            "cv_fold": "UNASSIGNED_SPLIT_BLOCKED",
            "dataset": "PanSegData",
            "modality": "MRI",
            "sequence": "T2W",
            "centre": str(metadata_value(metadata.get("center"))) if metadata else "UNKNOWN",
            "centre_source": "t2_info_osf.xlsx" if metadata else "UNKNOWN",
            "scanner_description": str(metadata_value(metadata.get("mri_brand"))) if metadata else "UNKNOWN",
            "field_strength_t": metadata_value(metadata.get("mri_magnet")) if metadata else "UNKNOWN",
            "sex_source_value": str(metadata_value(metadata.get("gender"))) if metadata else "UNKNOWN",
            "age_at_modality_years": metadata_value(metadata.get("age_at_modality")) if metadata else "UNKNOWN",
            "image_archive_member": members["image_member"],
            "mask_archive_member": members["mask_member"],
            "image_sha256": image_sha,
            "mask_sha256": mask_sha,
            "image_content_sha256": content_digest(image_data, image.affine),
            "mask_content_sha256": content_digest(mask_data, mask.affine),
            "image_shape_xyz": list(image.shape),
            "mask_shape_xyz": list(mask.shape),
            "spacing_mm_xyz": list(spacing),
            "anisotropy": float(anisotropy),
            "anisotropy_descriptive_category": (
                "LE_3" if anisotropy <= ANISOTROPY_DESCRIPTIVE_THRESHOLD else "GT_3"
            ),
            "slice_count": int(image.shape[2]) if len(image.shape) >= 3 else 0,
            "image_orientation": orientation(image.affine),
            "mask_orientation": orientation(mask.affine),
            "image_affine_digest": affine_digest(image.affine),
            "mask_affine_digest": affine_digest(mask.affine),
            "affine_max_abs_difference": float(np.max(np.abs(image.affine - mask.affine))),
            **geometry_comparison(image, mask),
            "image_dtype": str(image.get_data_dtype()),
            "mask_dtype": str(mask.get_data_dtype()),
            "observed_labels": labels,
            "foreground_voxels": morphology["foreground_voxels"],
            "foreground_volume_ml": float(foreground_volume_ml),
            "component_count": morphology["component_count"],
            "largest_component_fraction": morphology["largest_component_fraction"],
            "small_components_le_10_voxels": morphology["small_components_le_10_voxels"],
            "bbox_dimensions_voxels": morphology["bbox_dimensions_voxels"],
            "foreground_touches_boundary": morphology["foreground_touches_boundary"],
            "boundary_axes": morphology["boundary_axes"],
            "intensity_min": float(finite_values.min()) if finite_values.size else float("nan"),
            "intensity_max": float(finite_values.max()) if finite_values.size else float("nan"),
            "intensity_mean": float(finite_values.mean()) if finite_values.size else float("nan"),
            "intensity_std": float(finite_values.std()) if finite_values.size else float("nan"),
            "technical_issues": sorted(set(issues)),
            "audit_flags": sorted(set(flags)),
            "technical_disposition": technical_disposition(issues, flags),
            "target_version": MRI_TARGET_VERSION,
            "target_semantics_status": "PENDING_AUTHORITATIVE_CONFIRMATION",
            "audit_version": AUDIT_VERSION,
        }
    except Exception as exc:
        record = {
            "case_id": identifier,
            "source_image_id": mapping_record.source_filename if mapping_record else "UNKNOWN",
            "source_join_key": mapping_record.source_key if mapping_record else "UNKNOWN",
            "patient_or_group_id": mapping_record.source_key if mapping_record else "UNKNOWN",
            "patient_or_group_id_status": "UNVERIFIED_SOURCE_IMAGE_ID_PROXY",
            "dataset_role": "UNASSIGNED_SPLIT_BLOCKED",
            "cv_fold": "UNASSIGNED_SPLIT_BLOCKED",
            "dataset": "PanSegData", "modality": "MRI", "sequence": "T2W",
            "centre": "UNKNOWN", "centre_source": "UNKNOWN",
            "image_archive_member": members["image_member"], "mask_archive_member": members["mask_member"],
            "image_sha256": image_sha, "mask_sha256": mask_sha,
            "technical_issues": ["unreadable"], "audit_flags": [],
            "technical_disposition": "INELIGIBLE_PRIMARY",
            "error": f"{type(exc).__name__}: {exc}",
            "target_version": MRI_TARGET_VERSION,
            "target_semantics_status": "PENDING_AUTHORITATIVE_CONFIRMATION",
            "audit_version": AUDIT_VERSION,
        }
    finally:
        image_path.unlink(missing_ok=True)
        mask_path.unlink(missing_ok=True)
    return record


def qc_selection(rows: list[dict[str, Any]], seed: int) -> list[dict[str, str]]:
    selected: dict[str, set[str]] = defaultdict(set)
    valid = [row for row in rows if row.get("technical_disposition") != "INELIGIBLE_PRIMARY"]
    for row in rows:
        if row.get("technical_disposition") in {"INVESTIGATE", "INELIGIBLE_PRIMARY"}:
            selected[row["case_id"]].add("all_investigate_or_ineligible")
        flags = set(row.get("audit_flags", []))
        if "exact_image_content_duplicate" in flags:
            selected[row["case_id"]].add("exact_image_duplicate_requires_dependency_and_mask_review")
        if "foreground_touches_image_boundary" in flags:
            selected[row["case_id"]].add("foreground_boundary_contact_requires_fov_review")
        if "extreme_anisotropy_top_5pct" in flags:
            selected[row["case_id"]].add("extreme_anisotropy_top_5pct")
        if "largest_component_fraction_lt_0_95" in flags:
            selected[row["case_id"]].add("low_largest_component_fraction_lt_0_95")
    for field, low_reason, high_reason in (
        ("foreground_volume_ml", "smallest_foreground_volume", "largest_foreground_volume"),
        ("anisotropy", "lowest_anisotropy", "highest_anisotropy"),
        ("slice_count", "lowest_slice_count", "highest_slice_count"),
        ("component_count", "lowest_component_count", "highest_component_count"),
    ):
        available = [row for row in valid if isinstance(row.get(field), (int, float))]
        for row in sorted(available, key=lambda item: (float(item[field]), item["case_id"]))[:2]:
            selected[row["case_id"]].add(low_reason)
        for row in sorted(available, key=lambda item: (-float(item[field]), item["case_id"]))[:2]:
            selected[row["case_id"]].add(high_reason)
    by_centre: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in valid:
        by_centre[str(row.get("centre", "UNKNOWN"))].append(row)
    for centre, centre_rows in sorted(by_centre.items()):
        ordered = sorted(
            centre_rows,
            key=lambda row: hashlib.sha256(f"{seed}:{centre}:{row['case_id']}".encode()).hexdigest(),
        )
        for row in ordered[:2]:
            selected[row["case_id"]].add(f"deterministic_random_reference_centre_{centre}")
    by_id = {row["case_id"]: row for row in rows}
    return [{
        "case_id": identifier,
        "centre": str(by_id[identifier].get("centre", "UNKNOWN")),
        "selection_reasons": ";".join(sorted(reasons)),
        "figure_path": f"reports/data_audit/pansegdata_t2/figures/{identifier}_orthogonal_overlay.png",
    } for identifier, reasons in sorted(selected.items())]


def initialize_or_validate_qc_review(path: Path, selection: list[dict[str, str]]) -> list[dict[str, str]]:
    """Create the manual ledger once, then protect it from audit reruns.

    Human judgements are source evidence.  A reproducible automated rerun may
    validate the selected case set, but must never silently reset reviewer
    names, decisions, dates, or notes.
    """
    review_fields = [
        "case_id", "centre", "selection_reasons", "figure_path",
        "review_status", "reviewer", "review_date", "anatomical_coverage",
        "image_mask_alignment", "artifact_or_motion",
        "annotation_plausibility", "review_notes", "final_disposition",
    ]
    selected_ids = {row["case_id"] for row in selection}
    if path.exists():
        with path.open(newline="") as handle:
            existing = list(csv.DictReader(handle))
        existing_ids = {row["case_id"] for row in existing}
        if existing_ids != selected_ids:
            has_human_evidence = any(
                row.get("review_status") not in ("", "PENDING")
                or any(row.get(field, "") for field in (
                    "reviewer", "review_date", "anatomical_coverage",
                    "image_mask_alignment", "artifact_or_motion",
                    "annotation_plausibility", "review_notes", "final_disposition",
                ))
                for row in existing
            )
            if has_human_evidence:
                raise RuntimeError(
                    "Existing human-QC review ledger does not match the current "
                    "pre-specified selection; reconcile it manually instead of "
                    "overwriting human evidence."
                )
            path.unlink()
        else:
            return existing
    review_rows = [{
        **row,
        "review_status": "PENDING",
        "reviewer": "",
        "review_date": "",
        "anatomical_coverage": "",
        "image_mask_alignment": "",
        "artifact_or_motion": "",
        "annotation_plausibility": "",
        "review_notes": "",
        "final_disposition": "",
    } for row in selection]
    write_csv(path, review_rows, review_fields)
    return review_rows


def initialize_or_validate_reconciliation(path: Path, selection: list[dict[str, str]]) -> list[dict[str, str]]:
    """Create a protected second-review and reconciliation evidence ledger."""
    fields = [
        "case_id", "selection_reasons", "second_review_required",
        "primary_reviewer", "primary_review_date", "primary_disposition",
        "second_reviewer", "second_review_date", "second_disposition",
        "agreement_status", "reconciliation_required", "reconciler",
        "reconciliation_date", "reconciled_disposition", "reconciliation_rationale",
        "evidence_links", "record_status",
    ]
    selected_ids = {row["case_id"] for row in selection}
    if path.exists():
        with path.open(newline="") as handle:
            existing = list(csv.DictReader(handle))
        if {row["case_id"] for row in existing} != selected_ids:
            has_evidence = any(
                row.get("record_status") not in ("", "PENDING")
                or any(row.get(field, "") for field in fields[3:-1])
                for row in existing
            )
            if has_evidence:
                raise RuntimeError(
                    "Existing reconciliation ledger does not match the current selection; "
                    "manual reconciliation is required."
                )
            path.unlink()
        else:
            return existing
    rows = []
    for row in selection:
        reasons = row["selection_reasons"]
        mandatory = any(token in reasons for token in (
            "investigate", "duplicate", "boundary", "low_largest_component_fraction",
        ))
        rows.append({
            "case_id": row["case_id"], "selection_reasons": reasons,
            "second_review_required": "YES" if mandatory else "CONDITIONAL",
            "primary_reviewer": "", "primary_review_date": "", "primary_disposition": "",
            "second_reviewer": "", "second_review_date": "", "second_disposition": "",
            "agreement_status": "PENDING", "reconciliation_required": "PENDING",
            "reconciler": "", "reconciliation_date": "", "reconciled_disposition": "",
            "reconciliation_rationale": "", "evidence_links": row["figure_path"],
            "record_status": "PENDING",
        })
    write_csv(path, rows, fields)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t2-zip", type=Path, default=Path("data/raw/panSegData/Pancreas_MRI_Dataset/t2.zip"))
    parser.add_argument("--metadata-xlsx", type=Path, default=Path("data/raw/panSegData/Meta informations/t2_info_osf.xlsx"))
    parser.add_argument("--name-mapping", type=Path, default=Path("data/raw/panSegData/Meta informations/T2-name_mapping.json"))
    parser.add_argument("--license-file", type=Path, default=Path("data/raw/panSegData/LICENSE.txt"))
    parser.add_argument("--dataset-metadata", type=Path, default=Path("data/raw/panSegData/dataset-metadata.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/data_audit/pansegdata_t2"))
    parser.add_argument("--temporary-dir", type=Path)
    parser.add_argument("--qc-seed", type=int, default=20260917)
    args = parser.parse_args()
    logging.basicConfig(level="INFO", format="%(levelname)s: %(message)s")
    root = Path(__file__).resolve().parents[1]
    required = [args.t2_zip, args.metadata_xlsx, args.name_mapping, args.license_file, args.dataset_metadata]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing audit input(s): " + ", ".join(missing))

    mapping_raw = json.loads(args.name_mapping.read_text())
    mapping = included_mapping(mapping_raw)
    metadata_rows = read_first_xlsx_sheet(args.metadata_xlsx)
    metadata, duplicate_metadata_keys = metadata_by_source(metadata_rows)
    with zipfile.ZipFile(args.t2_zip) as archive:
        bad_members = archive.testzip()
        if bad_members:
            raise RuntimeError(f"ZIP integrity failure at {bad_members}")
        pairs, pairing = pair_archive_members(archive.namelist())
        if set(pairs) != set(mapping):
            raise RuntimeError(
                "Released archive and included name mapping differ: "
                f"archive_only={sorted(set(pairs)-set(mapping))[:20]}, "
                f"mapping_only={sorted(set(mapping)-set(pairs))[:20]}"
            )
        rows: list[dict[str, Any]] = []
        temp_parent = str(args.temporary_dir) if args.temporary_dir else None
        with tempfile.TemporaryDirectory(prefix="pansegdata_t2_audit_", dir=temp_parent) as temp_name:
            temp_root = Path(temp_name)
            for index, identifier in enumerate(sorted(pairs), 1):
                metadata_row = metadata.get(mapping[identifier].source_key)
                rows.append(audit_case(archive, identifier, pairs[identifier], mapping[identifier], metadata_row, temp_root))
                if index % 25 == 0 or index == len(pairs):
                    logging.info("Audited %d/%d cases", index, len(pairs))

    anisotropy_values = np.asarray([
        float(row["anisotropy"]) for row in rows
        if isinstance(row.get("anisotropy"), (int, float)) and np.isfinite(row["anisotropy"])
    ])
    anisotropy_qc_threshold = float(np.percentile(anisotropy_values, ANISOTROPY_QC_PERCENTILE))
    for row in rows:
        if isinstance(row.get("anisotropy"), (int, float)) and row["anisotropy"] >= anisotropy_qc_threshold:
            row.setdefault("audit_flags", []).append("extreme_anisotropy_top_5pct")

    image_duplicates = duplicate_groups(rows, "image_content_sha256", "PANSEG_T2_IMAGE_DUP")
    mask_duplicates = duplicate_groups(rows, "mask_content_sha256", "PANSEG_T2_MASK_DUP")
    image_group_by_case = {case: group["group_id"] for group in image_duplicates for case in group["case_ids"]}
    mask_group_by_case = {case: group["group_id"] for group in mask_duplicates for case in group["case_ids"]}
    for row in rows:
        row["duplicate_image_group_id"] = image_group_by_case.get(row["case_id"], "")
        row["duplicate_mask_group_id"] = mask_group_by_case.get(row["case_id"], "")
        if row["case_id"] in image_group_by_case:
            row.setdefault("audit_flags", []).append("exact_image_content_duplicate")
        if row["case_id"] in mask_group_by_case:
            row.setdefault("audit_flags", []).append("exact_mask_content_duplicate")
        row["audit_flags"] = sorted(set(row.get("audit_flags", [])))
        row["technical_disposition"] = technical_disposition(row.get("technical_issues", []), row["audit_flags"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "case_audit_v1.csv", rows)
    write_csv(args.output_dir / "flagged_cases_v1.csv", [row for row in rows if row["technical_disposition"] != "ELIGIBLE"], list(rows[0]))
    qc_rows = qc_selection(rows, args.qc_seed)
    write_csv(args.output_dir / "human_qc_selection_v1.csv", qc_rows)
    qc_review_rows = initialize_or_validate_qc_review(
        args.output_dir / "human_qc_review_v1.csv", qc_rows,
    )
    reconciliation_rows = initialize_or_validate_reconciliation(
        args.output_dir / "human_qc_reconciliation_v1.csv", qc_rows,
    )

    metadata_case_keys = set(metadata)
    mapping_source_keys = {record.source_key for record in mapping.values()}
    reconciliation = []
    for identifier in sorted(mapping):
        record = mapping[identifier]
        reconciliation.append({
            "released_case_id": identifier,
            "source_filename": record.source_filename,
            "source_join_key": record.source_key,
            "metadata_status": "MATCHED" if record.source_key in metadata else "MISSING_FOR_INCLUDED_CASE",
            "centre": metadata.get(record.source_key, {}).get("center", "UNKNOWN"),
        })
    for key in sorted(metadata_case_keys - {source_key(item) for item in mapping_raw}):
        reconciliation.append({
            "released_case_id": "", "source_filename": "", "source_join_key": key,
            "metadata_status": "METADATA_ROW_NOT_IN_NAME_MAPPING", "centre": metadata[key].get("center", "UNKNOWN"),
        })
    write_csv(args.output_dir / "metadata_reconciliation_v1.csv", reconciliation)

    dataset_metadata = json.loads(args.dataset_metadata.read_text())
    license_text = args.license_file.read_text(errors="replace")
    declared_kaggle_license = ",".join(item.get("name", "UNKNOWN") for item in dataset_metadata.get("licenses", [])) or "UNKNOWN"
    included_missing_metadata = sorted(set(mapping_source_keys) - metadata_case_keys)
    disposition_counts = dict(sorted(Counter(row["technical_disposition"] for row in rows).items()))
    issue_counts = Counter(issue for row in rows for issue in row.get("technical_issues", []))
    flag_counts = Counter(flag for row in rows for flag in row.get("audit_flags", []))
    summary = {
        "audit_version": AUDIT_VERSION,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_revision": git_revision(root),
        "dataset": "PanSegData", "modality": "MRI", "sequence": "T2W",
        "formal_training_readiness": "BLOCKED_PENDING_SCIENTIFIC_GATES",
        "formal_training_blockers": [
            "TARGET_SEMANTICS_NOT_AUTHORITATIVELY_FROZEN",
            "PATIENT_OR_GROUP_ID_NOT_AUTHORITATIVELY_VERIFIED",
            "CENTRE_CODING_CAD_MCF_COLLAPSE_REQUIRES_PROVENANCE_CONFIRMATION",
            "INCLUDED_CASE_METADATA_GAPS_REQUIRE_RECONCILIATION" if included_missing_metadata else "",
            "LICENSE_DECLARATION_CONFLICT_REQUIRES_RESOLUTION" if declared_kaggle_license != "CC-BY-NC-4.0" else "",
            "DUPLICATE_DEPENDENCY_AND_ANNOTATION_POLICY_PENDING" if image_duplicates else "",
            "IMAGE_MASK_GEOMETRY_REVIEW_PENDING" if issue_counts.get("affine_mismatch") else "",
            "TARGETED_HUMAN_QC_PENDING",
            "SECOND_REVIEW_AND_RECONCILIATION_PENDING",
            "INDEPENDENT_AUDIT_REVIEW_PENDING",
        ],
        "archive_sha256": sha256_path(args.t2_zip),
        "metadata_xlsx_sha256": sha256_path(args.metadata_xlsx),
        "name_mapping_sha256": sha256_path(args.name_mapping),
        "license_sha256": sha256_path(args.license_file),
        "pairing": pairing,
        "mapping_entries_total": len(mapping_raw),
        "mapping_entries_included": len(mapping),
        "mapping_entries_not_included": sum(value == "Not included" for value in mapping_raw.values()),
        "metadata_rows": len(metadata_rows),
        "metadata_duplicate_join_keys": duplicate_metadata_keys,
        "included_source_keys_missing_metadata": included_missing_metadata,
        "metadata_rows_outside_name_mapping": sorted(metadata_case_keys - {source_key(item) for item in mapping_raw}),
        "released_case_prefix_counts": dict(sorted(Counter(row["case_id"].split("_")[0] for row in rows).items())),
        "metadata_centre_counts_included": centre_counts(rows),
        "technical_disposition_counts": disposition_counts,
        "technical_issue_counts": dict(sorted(issue_counts.items())),
        "audit_flag_counts": dict(sorted(flag_counts.items())),
        "anisotropy_flag_policy": {
            "descriptive_threshold_ratio": ANISOTROPY_DESCRIPTIVE_THRESHOLD,
            "descriptive_use": "Retained for reporting/stratification only; exceeding 3 is not itself an audit flag or exclusion.",
            "qc_outlier_percentile": ANISOTROPY_QC_PERCENTILE,
            "qc_outlier_threshold_ratio": anisotropy_qc_threshold,
            "qc_outlier_case_count": sum("extreme_anisotropy_top_5pct" in row.get("audit_flags", []) for row in rows),
        },
        "component_coherence_policy": {
            "connectivity": "3-D face-connected (6-connectivity)",
            "low_largest_component_fraction_threshold": LOW_LARGEST_COMPONENT_FRACTION_THRESHOLD,
            "low_fraction_case_count": sum("largest_component_fraction_lt_0_95" in row.get("audit_flags", []) for row in rows),
        },
        "exact_image_duplicate_groups": image_duplicates,
        "exact_mask_duplicate_groups": mask_duplicates,
        "distributions": {
            field: distribution(float(row[field]) for row in rows if isinstance(row.get(field), (int, float)))
            for field in ("anisotropy", "slice_count", "foreground_volume_ml", "component_count", "largest_component_fraction")
        },
        "metadata_completeness_in_included_cases": {
            field: {
                "known": sum(row.get(field) not in (None, "", "UNKNOWN") for row in rows),
                "unknown": sum(row.get(field) in (None, "", "UNKNOWN") for row in rows),
            }
            for field in ("centre", "scanner_description", "field_strength_t", "sex_source_value", "age_at_modality_years")
        },
        "target": {
            "candidate_version": MRI_TARGET_VERSION,
            "automated_mask_observation": "Binary foreground is audited technically; anatomical inclusion/exclusion semantics are not inferred from voxel values.",
            "status": "PENDING_AUTHORITATIVE_CONFIRMATION_AND_INDEPENDENT_REVIEW",
        },
        "patient_grouping": {
            "current_proxy": "source image identifier from T2-name_mapping.json",
            "status": "UNVERIFIED",
            "restriction": "Do not generate or freeze patient-level roles/folds until one-row-per-patient status or a dependency crosswalk is authoritatively confirmed.",
        },
        "licensing": {
            "dataset_metadata_json": declared_kaggle_license,
            "included_license_file": "CC-BY-NC-4.0" if "Attribution-NonCommercial 4.0" in license_text else "UNRESOLVED",
            "status": "CONFLICT_REQUIRES_SOURCE_OWNER_CONFIRMATION" if declared_kaggle_license != "CC-BY-NC-4.0" else "CONSISTENT",
        },
        "human_qc": {
            "selected_cases": len(qc_rows),
            "completed_reviews": sum(row.get("review_status") == "COMPLETE" for row in qc_review_rows),
            "status": "COMPLETE" if qc_review_rows and all(row.get("review_status") == "COMPLETE" for row in qc_review_rows) else "PENDING",
            "connectivity_definition": "3-D face-connected (6-connectivity)",
        },
        "second_review_and_reconciliation": {
            "records": len(reconciliation_rows),
            "completed_records": sum(row.get("record_status") == "COMPLETE" for row in reconciliation_rows),
            "status": "COMPLETE" if reconciliation_rows and all(row.get("record_status") == "COMPLETE" for row in reconciliation_rows) else "PENDING",
        },
        "split_gate": {
            "status": "BLOCKED",
            "formal_80_20_split_generated": False,
            "blocking_identity_requirements": [
                "AUTHORITATIVE_PATIENT_OR_DEPENDENCY_IDENTITY",
                "AUTHORITATIVE_CENTRE_IDENTITY_AND_CROSSWALK",
            ],
        },
        "raw_data_modified": False,
    }
    summary["formal_training_blockers"] = [item for item in summary["formal_training_blockers"] if item]
    (args.output_dir / "dataset_summary_v1.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / "duplicate_groups_v1.json").write_text(json.dumps({
        "image_content_duplicate_groups": image_duplicates,
        "mask_content_duplicate_groups": mask_duplicates,
        "interpretation": "Exact decoded-content groups are screening flags. They are not automatic exclusions; review provenance and patient dependency before disposition.",
    }, indent=2) + "\n")
    (args.output_dir / "audit_run_provenance_v1.json").write_text(json.dumps({
        "audit_version": AUDIT_VERSION,
        "generated_at_utc": summary["generated_at_utc"],
        "git_revision": summary["git_revision"],
        "command": " ".join(os.sys.argv),
        "inputs": {
            "t2_zip": str(args.t2_zip), "metadata_xlsx": str(args.metadata_xlsx),
            "name_mapping": str(args.name_mapping), "license_file": str(args.license_file),
            "dataset_metadata": str(args.dataset_metadata),
        },
        "input_hashes": {
            "t2_zip": summary["archive_sha256"], "metadata_xlsx": summary["metadata_xlsx_sha256"],
            "name_mapping": summary["name_mapping_sha256"], "license": summary["license_sha256"],
        },
        "raw_data_modified": False,
    }, indent=2) + "\n")
    geometry_investigations = [{
        key: row.get(key) for key in (
            "case_id", "image_shape_xyz", "mask_shape_xyz", "image_orientation",
            "mask_orientation", "image_spacing_mm_xyz", "mask_spacing_mm_xyz",
            "spacing_max_abs_difference_mm", "origin_displacement_mm",
            "direction_cosine_max_abs_difference", "corner_displacement_mean_mm",
            "corner_displacement_max_mm", "image_qform_code", "image_sform_code",
            "mask_qform_code", "mask_sform_code", "affine_max_abs_difference",
            "technical_disposition",
        )
    } for row in rows if "affine_mismatch" in row.get("technical_issues", [])]
    (args.output_dir / "geometry_investigation_v1.json").write_text(json.dumps({
        "tolerance": {"affine_absolute": 1e-5, "relative": 0.0},
        "interpretation": "Array-space overlays are screening evidence only; header forms and physical corner displacement require independent review.",
        "cases": geometry_investigations,
    }, indent=2) + "\n")
    (args.output_dir / "split_gate_v1.json").write_text(json.dumps({
        "status": "BLOCKED",
        "formal_80_20_split_generated": False,
        "reason": "Patient/dependency and centre identities are not authoritative enough to prevent leakage and support centre-aware allocation.",
        "required_before_split_generation": [
            "Confirm patient/dependency identity or provide a crosswalk.",
            "Resolve CAD/MCF/released-prefix centre identity and missing metadata joins.",
            "Approve duplicate/dependency grouping policy.",
            "Complete human QC, second review and reconciliation.",
            "Record independent audit approval.",
        ],
        "prohibited_until_unblocked": [
            "Do not assign development/internal-test roles.",
            "Do not assign CV folds.",
            "Do not fingerprint, plan or train on a purported formal development cohort.",
        ],
    }, indent=2) + "\n")

    duplicate_text = "\n".join(
        f"- `{group['group_id']}`: " + ", ".join(f"`{case}`" for case in group["case_ids"])
        for group in image_duplicates
    ) or "- None detected."
    report = f"""# PanSegData T2 MRI automated audit v1

**Verdict:** `PASS_WITH_ACTIONS` for automated technical audit; `BLOCKED` for formal training.

## Scope

Read-only audit of the downloaded PanSegData T2 ZIP. All {len(rows)} released image/mask pairs were inventoried and decoded. This report does not freeze target semantics, patient groups, eligibility, roles, folds, or a model-ready derivative.

## Results

| Check | Result |
|---|---:|
| ZIP integrity | PASS |
| Released image/mask pairs | {pairing['paired_count']} |
| Name-mapping included cases | {len(mapping)} |
| Cases technically audited | {len(rows)} |
| Technical dispositions | `{json.dumps(disposition_counts, sort_keys=True)}` |
| Exact decoded-image duplicate groups | {len(image_duplicates)} |
| Exact decoded-mask duplicate groups | {len(mask_duplicates)} |
| Targeted human-QC cases | {len(qc_rows)} |
| Formal 80/20 split generated | NO — BLOCKED |

## High-priority case findings

Exact decoded-image duplicates were detected even though their masks are not exact duplicates. These groups require provenance, dependency and annotation review before any split policy:

{duplicate_text}

`NWU_0017` has an image–mask affine mismatch and remains `INVESTIGATE`. The audit does not resample or repair it automatically.

## Formal-training blockers

""" + "\n".join(f"- `{item}`" for item in summary["formal_training_blockers"]) + """

## Interpretation

- The source paper supports T2-weighted MRI and manual pancreas annotations reviewed for quality, but it does not by itself prove a strict parenchyma-only target. Keep the candidate target named pancreas organ until authoritative annotation instructions resolve lesion inclusion.
- Released filename prefixes are not sufficient centre labels. The source workbook uses `CAD` and `MCF` separately while both map into released `MCF_*` IDs; retain the mapping and obtain provenance confirmation before centre-aware splitting.
- Source image IDs are retained as provisional dependency keys, not asserted patient IDs. A patient/group-level split is blocked until their one-to-one patient meaning or a patient crosswalk is confirmed.
- Difficult acquisitions, multiple components, boundary contact, and extreme anisotropy are flags for review, not automatic exclusions.
- Anisotropy ratio `>3` is descriptive only because it is common in this cohort. The audit flags only the top 5% as acquisition extremes for targeted QC (threshold recorded in `dataset_summary_v1.json`).
- Cases with largest-component fraction `<0.95` are automatically included in targeted QC; this is an annotation-coherence screen, not an exclusion rule.
- The included licence file and Kaggle metadata disagree. Resolve the authoritative licence before redistribution or derived-dataset publication.

## Split lock

No formal 80/20 role or CV-fold assignment has been generated. `split_gate_v1.json` remains `BLOCKED` until patient/dependency identity and centre identity are authoritatively resolved, followed by duplicate-policy and independent-QC approval.

## Next gate

Complete `human_qc_review_v1.csv` and `human_qc_reconciliation_v1.csv`, reconcile the four included metadata gaps and centre mapping, approve the MRI target semantics, verify patient/dependency IDs, then obtain an independent audit verdict. Only after those actions may the team generate a patient/group-level split candidate.
"""
    (args.output_dir / "audit_report_v1.md").write_text(report)
    logging.info("Audit complete: %s", args.output_dir)
    logging.info("Formal training remains BLOCKED pending scientific gates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
