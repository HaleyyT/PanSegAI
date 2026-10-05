#!/usr/bin/env python3
"""Package verified MRI fingerprints and a runnable smoke handoff for Kaggle.

This does not assign formal roles or approve pending reviews. The complete
source is checked against the existing audit; only four technical smoke pairs
are exported while the formal development manifest is unavailable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ["AHN_0001", "AHN_0002", "AHN_0003", "AHN_0004"]


def digest(handle):
    value = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def archive(folder):
    destination = folder.with_suffix(".zip")
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as z:
        for item in sorted(folder.rglob("*")):
            if item.is_file():
                z.write(item, item.relative_to(folder.parent))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New output directory; existing results are never overwritten.")
    args = parser.parse_args()
    output = args.output_root.resolve()
    raw = ROOT / "data/raw/panSegData/Pancreas_MRI_Dataset/t2.zip"
    audit = ROOT / "reports/data_audit/pansegdata_t2"
    rows = list(csv.DictReader((audit / "case_audit_v1.csv").open()))
    provenance = json.loads((audit / "audit_run_provenance_v1.json").read_text())
    if output.exists() or output.is_relative_to(ROOT / "data/raw"):
        raise ValueError("Choose a fresh output directory outside immutable data/raw.")
    if len(rows) != 382 or len({r['case_id'] for r in rows}) != 382:
        raise ValueError("Audit membership is not the expected unique 382 cases.")
    with raw.open("rb") as handle:
        if digest(handle) != provenance["input_hashes"]["t2_zip"]:
            raise ValueError("Source archive changed since the audited release.")
    # Verify every NIfTI member, not just the surrounding ZIP checksum.
    with zipfile.ZipFile(raw) as source:
        names = source.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP member names.")
        expected = {r[k] for r in rows for k in ('image_archive_member', 'mask_archive_member')}
        if {n for n in names if n.endswith(('.nii', '.nii.gz'))} != expected:
            raise ValueError("Source NIfTI membership does not match audited pairs.")
        for i, row in enumerate(rows, 1):
            for kind in ("image", "mask"):
                with source.open(row[f"{kind}_archive_member"]) as handle:
                    if digest(handle) != row[f"{kind}_sha256"]:
                        raise ValueError(f"Source fingerprint mismatch: {row['case_id']} {kind}")
            if i % 50 == 0 or i == len(rows):
                print(f"Verified source pairs: {i}/{len(rows)}", flush=True)
        output.mkdir(parents=True)
        fingerprints = output / "pansegai_mri_t2_canonical_source_fingerprints_v1"
        fingerprints.mkdir()
        fields = ['case_id', 'image_archive_member', 'mask_archive_member',
                  'image_sha256', 'mask_sha256', 'image_content_sha256',
                  'mask_content_sha256', 'image_shape_xyz', 'spacing_mm_xyz',
                  'image_affine_digest', 'mask_affine_digest']
        with (fingerprints / "source_fingerprints.csv").open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        write_json(fingerprints / "source_contract.json", {
            "status": "SOURCE_IDENTITY_VERIFIED_NOT_SPLIT_AUTHORITY",
            "case_count": len(rows), "source_zip_sha256": provenance['input_hashes']['t2_zip'],
            "audit_version": provenance['audit_version'],
            "canonical_content_fingerprints": "Copied from audit of byte-identical source; not recomputed by this packaging run",
            "all_member_byte_hashes_verified": True,
        })
        smoke = output / "pansegai_mri_t2_four_case_smoke_source_v1"
        smoke.mkdir()
        for row in rows:
            if row['case_id'] in CASES:
                if row['technical_disposition'] != 'ELIGIBLE' or row['duplicate_image_group_id']:
                    raise ValueError('Smoke selection is no longer audit-safe.')
                for kind in ('image', 'mask'):
                    member = row[f'{kind}_archive_member']
                    destination = smoke / Path(member)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(source.read(member))
        write_json(smoke / 'scope.json', {'case_ids': CASES,
                   'status': 'TECHNICAL_SMOKE_ONLY_NOT_FROZEN_DEVELOPMENT'})
    # Include exactly the small runtime and evidence needed, not private data.
    code = output / 'pansegai_mri_kaggle_readiness_code_v1'
    code.mkdir()
    paths = ['src/pansegai/__init__.py', 'src/pansegai/data/__init__.py',
             'src/pansegai/data/mri_audit.py', 'src/pansegai/data/mri_nnunet_preprocessing.py',
             'scripts/run_mri_kaggle_smoke.py',
             'configs/labels/pansegai_mri_pancreas_organ_t2_candidate_v1.json',
             'reports/data_audit/pansegdata_t2/case_audit_v1.csv',
             'reports/data_audit/pansegdata_t2/dataset_summary_v1.json',
             'reports/data_audit/pansegdata_t2/split_gate_v1.json']
    for relative in paths:
        destination = code / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / relative).read_bytes())
    write_json(code / 'package_contract.json', {
        'status': 'SMOKE_READY_FORMAL_BLOCKED', 'smoke_case_ids': CASES,
        'training_launched': False, 'epoch_limit': None,
        'code_revision': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
        'no_formal_manifest_created': True,
    })
    zips = [archive(folder) for folder in (fingerprints, smoke, code)]
    write_json(output / 'packaging_verification.json', {
        'verified_pairs': len(rows), 'smoke_pairs': len(CASES),
        'formal_development_package_created': False, 'frozen_protocol_created': False,
        'zip_sha256': {z.name: digest(z.open('rb')) for z in zips},
    })
    print('\n'.join(str(z) for z in zips))


if __name__ == '__main__':
    main()
