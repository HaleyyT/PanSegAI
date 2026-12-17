#!/usr/bin/env python3
"""Create fresh frozen protocol, fingerprints, DEV-only source and Kaggle code ZIPs.

Never changes raw data or previous QC ledgers. Full source bytes are checked
against the audit before export. Locked data are NOT exported to Kaggle.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pansegai.data.mri_audit import sha256_stream
from pansegai.data.mri_governed_workflow import (
    assign_groups, checked_path, file_hash, fold_splits, read_rows, seal,
    select_cohort, write_json, write_rows, verify_seal,
)
from pansegai.data.mri_nnunet_preprocessing import load_frozen_manifest


def archive(folder: Path) -> Path:
    destination = folder.with_suffix(".zip")
    # NIfTI gzip members already compress well; avoid wasting another pass.
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_STORED) as output:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                output.write(path, path.relative_to(folder.parent))
    return destination


def export_runtime(code: Path, policy: dict, revision: str) -> None:
    runtime_paths = ["src/pansegai/__init__.py", "src/pansegai/data/__init__.py",
                     "src/pansegai/data/mri_audit.py", "src/pansegai/data/mri_nnunet_preprocessing.py",
                     "src/pansegai/data/mri_governed_workflow.py", "scripts/run_mri_approved_kaggle.py"]
    for relative in runtime_paths:
        destination = code / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    write_json(code / "mri_workflow_code.json", {"protocol_version": policy["protocol_version"], "git_base": revision,
               "source_portability": "Exact bytes or identical decoded voxels/geometry after gzip extraction"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, help="Optional fresh metadata-only directory to retain in Git")
    parser.add_argument("--runtime-protocol", type=Path, help="Export a portable runtime v2 only; preserve an existing frozen protocol/source release")
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output.exists() or output.is_relative_to(ROOT / "data/raw"):
        raise ValueError("Use a fresh output directory outside immutable raw data")
    if args.evidence_root and args.evidence_root.exists():
        raise ValueError("Evidence directory already exists; do not overwrite a recorded freeze")
    if args.runtime_protocol:
        verify_seal(args.runtime_protocol)
        policy = json.loads((args.runtime_protocol / "protocol.json").read_text())
        output.mkdir(parents=True)
        code = output / "pansegai_mri_t2_workflow_code_v2"
        code.mkdir()
        export_runtime(code, policy, subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
        seal(code)
        zip_path = archive(code)
        write_json(output / "runtime_verification.json", {"compatible_protocol": policy["protocol_version"],
                   "zip_sha256": file_hash(zip_path), "source_and_manifest_changed": False})
        print(zip_path)
        return
    policy = json.loads((ROOT / "configs/experiments/mri_approved_preprocessing_v1.json").read_text())
    if policy["status"] != "FROZEN" or policy["approval_owner"] != "Haley":
        raise ValueError("Explicit eligibility-policy adoption is required")
    audit_root = ROOT / "reports/data_audit/pansegdata_t2"
    audit = read_rows(audit_root / "case_audit_v1.csv")
    screening = read_rows(audit_root / "automated_qc_review_v1/final_decisions/cohort_qc_dispositions_v1.csv")
    identity = json.loads((ROOT / "configs/data/pansegdata_t2_identity_centre_policy_candidate_v1.json").read_text())
    selected, exclusions = select_cohort(audit, screening, identity)
    assigned = assign_groups(selected, policy["seed"], policy["locked_fraction"])
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_zip = ROOT / "data/raw/panSegData/Pancreas_MRI_Dataset/t2.zip"
    provenance = json.loads((audit_root / "audit_run_provenance_v1.json").read_text())
    if file_hash(source_zip) != provenance["input_hashes"]["t2_zip"]:
        raise ValueError("Raw archive changed since audited release")
    output.mkdir(parents=True)
    protocol = output / "pansegai_mri_t2_frozen_protocol_v1"
    source = output / "pansegai_mri_t2_development_source_v1"
    fingerprints = output / "pansegai_mri_t2_source_fingerprints_v1"
    code = output / "pansegai_mri_t2_workflow_code_v1"
    for folder in (protocol, source, fingerprints, code):
        folder.mkdir()
    write_json(protocol / "protocol.json", policy)
    target = json.loads((ROOT / "configs/labels/pansegai_mri_pancreas_organ_t2_candidate_v1.json").read_text())
    target.update(status="FROZEN", target_version="pansegai_mri_source_pancreas_t2_v1",
                  formal_use="Approved screening-based primary cohort; clinical annotation limitations retained.")
    write_json(protocol / "target_mapping.json", target)
    geometry = json.loads((ROOT / "configs/geometry/pansegdata_t2_geometry_policy_v1.json").read_text())
    geometry.update(status="FROZEN", decision="Haley adopted documented tolerances and NWU_0017 keep-with-flag exception; no source repair.")
    write_json(protocol / "geometry_policy.json", geometry)
    write_json(protocol / "identity_policy.json", {**identity, "status": "FROZEN", "approval_owner": "Haley"})
    manifest = []
    for row in assigned:
        manifest.append({
            "derived_case_id": row["case_id"], "source_case_id": row["case_id"],
            "patient_id": "T2_RELEASE_CASE_" + row["case_id"],
            "patient_identity_basis": "SOURCE_T2_ONE_CASE_PER_PATIENT_ASSUMPTION_NOT_DIRECT_IDENTIFIERS",
            "dependency_group_id": row["dependency_unit"], "duplicate_group_id": "NONE",
            "split_unit_id": row["dependency_unit"], "canonical_centre": row["canonical_centre"],
            "dataset_role": row["dataset_role"], "cv_fold": row["cv_fold"],
            "source_image_path": row["image_archive_member"], "source_mask_path": row["mask_archive_member"],
            "source_image_sha256": row["image_sha256"], "source_mask_sha256": row["mask_sha256"],
            "technical_disposition": row["adopted_disposition"], "review_status": "RESOLVED",
            "review_basis": "SCREENING_ELIGIBILITY_ADOPTED_BY_HALEY_NOT_CLINICAL_ADJUDICATION",
            "manifest_status": "FROZEN", "target_version": target["target_version"],
            "split_manifest_version": policy["protocol_version"],
            "duplicate_policy_version": "EXCLUDE_ALL_EXACT_IMAGE_DUPLICATES_V1",
            "geometry_policy_version": geometry["geometry_policy_version"],
            "source_dataset_version": provenance["audit_version"], "code_version": revision,
            "provenance_evidence_path": "cohort_screening_evidence.csv",
            "geometry_review_status": "APPROVED", "geometry_review_evidence": "geometry_policy.json",
            "screening_flags": row["screening_flags"],
        })
    write_rows(protocol / "manifest.csv", manifest)
    load_frozen_manifest(protocol / "manifest.csv", target["target_version"], geometry["geometry_policy_version"])
    write_json(protocol / "splits_final.json", fold_splits(manifest))
    write_rows(protocol / "exclusions.csv", exclusions)
    shutil.copy2(audit_root / "automated_qc_review_v1/final_decisions/cohort_qc_dispositions_v1.csv", protocol / "cohort_screening_evidence.csv")
    shutil.copy2(ROOT / "docs/decisions/MRI_Approved_Preprocessing_Kaggle_Guide_v1.md", protocol / "README.md")
    shutil.copy2(ROOT / "configs/data/pansegdata_t2_license_decision_v1.json", protocol / "license_decision.json")
    shutil.copy2(ROOT / "data/raw/panSegData/LICENSE.txt", source / "LICENSE.txt")
    # Check every source pair, including excluded/locked pairs, against the
    # original audit. Export only frozen DEVELOPMENT rows, without modification.
    dev = {r["source_case_id"] for r in manifest if r["dataset_role"] == "DEVELOPMENT"}
    with zipfile.ZipFile(source_zip) as raw:
        names = raw.namelist()
        expected = {r[k] for r in audit for k in ("image_archive_member", "mask_archive_member")}
        if len(names) != len(set(names)) or {n for n in names if n.endswith((".nii", ".nii.gz"))} != expected:
            raise ValueError("Unexpected or duplicate raw NIfTI membership")
        for index, row in enumerate(audit, 1):
            for kind in ("image", "mask"):
                member = row[f"{kind}_archive_member"]
                with raw.open(member) as handle:
                    if sha256_stream(handle) != row[f"{kind}_sha256"]:
                        raise ValueError(f"Raw member mismatch: {member}")
                if row["case_id"] in dev:
                    destination = checked_path(source, member)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with raw.open(member) as handle, destination.open("wb") as sink:
                        shutil.copyfileobj(handle, sink)
            if index % 50 == 0 or index == len(audit):
                print(f"Verified raw pairs: {index}/{len(audit)}", flush=True)
    write_json(source / "mri_source_scope.json", {"status": "FROZEN_DEVELOPMENT_ONLY", "case_ids": sorted(dev),
               "protocol_manifest_sha256": file_hash(protocol / "manifest.csv")})
    # Canonical decoded fingerprints are inherited from the byte-identical
    # audited source; this packaging pass rechecks byte hashes, not re-invents them.
    fields = ["case_id", "image_archive_member", "mask_archive_member", "image_sha256", "mask_sha256",
              "image_content_sha256", "mask_content_sha256"]
    write_rows(fingerprints / "source_fingerprints.csv", [{key: r[key] for key in fields} for r in audit])
    write_json(fingerprints / "fingerprint_contract.json", {"verified_raw_pairs": len(audit),
               "canonical_basis": "Existing audit of byte-identical source", "raw_zip_sha256": file_hash(source_zip)})
    export_runtime(code, policy, revision)
    hashes = {folder.name: seal(folder) for folder in (protocol, source, fingerprints, code)}
    zips = [archive(folder) for folder in (protocol, source, fingerprints, code)]
    summary = {"status": "PACKAGED_NOT_KAGGLE_EXECUTED", "audited": len(audit), "retained": len(manifest),
               "development": len(dev), "locked": len(manifest) - len(dev), "excluded": len(exclusions),
               "centre_role_fold_counts": dict(Counter(f"{r['canonical_centre']}|{r['dataset_role']}|{r['cv_fold']}" for r in manifest)),
               "payload_file_counts": {name: len(value) for name, value in hashes.items()},
               "zip_sha256": {z.name: file_hash(z) for z in zips},
               "runtime_limit_note": "Timeout budgets enforced; successful MRI runtime requires a Kaggle pilot, not yet measured."}
    write_json(output / "packaging_verification.json", summary)
    if args.evidence_root:
        # Only metadata: no scans, masks, preprocessed arrays or model weights.
        shutil.copytree(protocol, args.evidence_root)
        shutil.copy2(output / "packaging_verification.json", args.evidence_root / "packaging_verification.json")
    print(json.dumps(summary, indent=2))
    print("\n".join(str(z) for z in zips))


if __name__ == "__main__":
    main()
