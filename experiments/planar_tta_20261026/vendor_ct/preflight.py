"""Frozen development-only input checks; no training occurs here."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
MANIFEST_SHA = 'b86118a789847d622986c580074f675e22384111041c26baabd9cf2a99cc6494'
CONTRACT_SHA = 'fb1925a99ac09530fdb5f1335728771ebd8095c2f9a8a191187fb8550424da3c'
DATASET = 'Dataset901_MSDTask07CT'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def readcsv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))

def expected_splits(rows):
    dev = [r for r in rows if r['role'] == 'development']
    ids = {r['case_id'] for r in dev}
    return [{'train': sorted(ids - {r['case_id'] for r in dev if r['cv_fold'] == str(i)}),
             'val': sorted(r['case_id'] for r in dev if r['cv_fold'] == str(i))} for i in range(3)]

def validate_dataset(root, rows):
    root = Path(root)
    dev = {r['case_id'] for r in rows if r['role'] == 'development'}
    require(len(rows) == 279 and len({r['case_id'] for r in rows}) == 279, 'Manifest duplicate/count error')
    require(Counter(r['role'] for r in rows) == {'development':223, 'internal_test':56}, 'Manifest roles changed')
    require(Counter(r['cv_fold'] for r in rows if r['role']=='development') == {'0':75,'1':74,'2':74}, 'Fold counts changed')
    for name, frozen in [('dataset.json','dataset.json'), ('nnUNetPlans.json','plans.json'), ('dataset_fingerprint.json','dataset_fingerprint.json')]:
        require(json.loads((root/name).read_text()) == json.loads((HERE/'anchors'/frozen).read_text()), f'{name} differs from corrected baseline')
    require(json.loads((root/'splits_final.json').read_text()) == expected_splits(rows), 'Frozen split mismatch')
    folder = root/'nnUNetPlans_3d_fullres'
    require(not list(folder.glob('*.npz')) and not list(folder.glob('*.npy')), 'Legacy training storage is unsupported')
    for suffix in ('.b2nd', '_seg.b2nd', '.pkl'):
        paths = [p for p in folder.glob('*'+suffix) if suffix != '.b2nd' or not p.name.endswith('_seg.b2nd')]
        require({p.name.removesuffix(suffix) for p in paths} == dev, f'{suffix} missing/unexpected/locked case')
        require(all(p.stat().st_size > 0 for p in paths), f'Empty {suffix} payload')
    gts = list((root/'gt_segmentations').glob('*.nii*'))
    require({p.name.removesuffix('.gz').removesuffix('.nii') for p in gts} == dev and len(gts)==223, 'Ground truth set must equal development cohort')
    return expected_splits(rows)

def run(input_root, out):
    input_root, out = Path(input_root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    require(sha(HERE/'anchors/manifest.csv') == MANIFEST_SHA, 'Bundled manifest hash changed')
    rows = readcsv(HERE/'anchors/manifest.csv')
    candidates = [p for p in input_root.rglob('run_contract.json') if sha(p) == CONTRACT_SHA]
    require(len(candidates)==1, 'Attach exactly one corrected preprocessing dataset with the pinned contract')
    contract = candidates[0]
    root = contract.parent/'nnUNet_preprocessed'/DATASET
    splits = validate_dataset(root, rows)
    # Read every training payload once and record its identity. These hashes
    # establish paired input equality, not an independent source-content audit.
    inventory = {str(p.relative_to(root)): sha(p) for p in sorted((root/'nnUNetPlans_3d_fullres').iterdir()) if p.is_file()}
    (out/'training_payload_hashes.json').write_text(json.dumps(inventory, indent=2))
    result = {'status':'PASS', 'dataset_root':str(root), 'raw_root':str(contract.parent/'nnUNet_raw'),
              'manifest_sha256':MANIFEST_SHA, 'preprocessing_contract_sha256':CONTRACT_SHA,
              'training_payload_inventory_sha256':sha(out/'training_payload_hashes.json'),
              'fold':0, 'train_ids':splits[0]['train'], 'validation_ids':splits[0]['val'],
              'locked_cases_used':0}
    (out/'preflight.json').write_text(json.dumps(result, indent=2))
    return result
