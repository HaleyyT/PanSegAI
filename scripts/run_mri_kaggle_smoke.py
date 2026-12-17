#!/usr/bin/env python3
"""Resolve attached MRI packages and verify four-case Kaggle data preparation.

Run from a writable working directory. No training or nnU-Net planning is
launched: source identity and derivative layout are tested independently.
"""
import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pansegai.data.mri_nnunet_preprocessing import (
    build_nnunet_derivative, discover_smoke_manifest, load_target_mapping, sha256_path,
)


def unique(root, pattern):
    found = sorted(root.rglob(pattern))
    if len(found) != 1:
        raise ValueError(f'Attach exactly one {pattern}; found {len(found)}.')
    return found[0]


def fingerprint_lookup(path):
    rows = list(csv.DictReader(path.open()))
    required = {'case_id', 'image_archive_member', 'mask_archive_member', 'image_sha256', 'mask_sha256'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('Missing or empty canonical source fingerprint fields.')
    result = {r['case_id']: r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate case IDs in canonical fingerprints.')
    for row in rows:
        for kind in ('image', 'mask'):
            name = row[f'{kind}_archive_member']
            posix, windows = PurePosixPath(name), PureWindowsPath(name)
            if (not name or posix.root or windows.root or windows.drive
                    or '..' in posix.parts or '..' in windows.parts):
                raise ValueError('Unsafe canonical source member path.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path('/kaggle/input'))
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    index = unique(args.input_root, 'source_fingerprints.csv')
    fingerprints = fingerprint_lookup(index)
    source = unique(args.input_root, 'scope.json')
    scope = json.loads(source.read_text())
    if scope['status'] != 'TECHNICAL_SMOKE_ONLY_NOT_FROZEN_DEVELOPMENT':
        raise ValueError('Expected the explicit smoke source package.')
    target = load_target_mapping(ROOT / 'configs/labels/pansegai_mri_pancreas_organ_t2_candidate_v1.json', 'SMOKE')
    audit = list(csv.DictReader((ROOT / 'reports/data_audit/pansegdata_t2/case_audit_v1.csv').open()))
    source_root = source.parent
    for case in scope['case_ids']:
        for kind in ('image', 'mask'):
            row = fingerprints[case]
            path = source_root / row[f'{kind}_archive_member']
            if sha256_path(path) != row[f'{kind}_sha256']:
                raise ValueError(f'Canonical source mismatch: {case} {kind}')
    rows = discover_smoke_manifest(source_root / 't2/imagesTr', source_root / 't2/labelsTr',
                                  scope['case_ids'], target['target_version'], audit)
    result = build_nnunet_derivative(rows, target, args.output_root, 901, 'SMOKE', ROOT)
    result['canonical_source_package_checked'] = True
    result['training_launched'] = False
    (args.output_root / 'run_contract.json').write_text(json.dumps(result, indent=2) + '\n')
    bundle = args.output_root.with_suffix('.zip')
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(args.output_root.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(args.output_root.parent))
    print(json.dumps(result, indent=2))
    print(f'Smoke output ZIP: {bundle}')


if __name__ == '__main__':
    main()
