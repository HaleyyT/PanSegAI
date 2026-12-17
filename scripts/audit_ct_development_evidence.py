"""Read-only CT development audit; never load locked-test images or labels.

Writes NEW evidence only. Historical CSVs are checked against original-grid
binary masks. Surface metrics use the existing symmetric pooled HD95 definition.
NSD is deliberately missing: the evaluation policy has no approved tolerance.
Largest-component results are exploratory, not a selected deployment policy.
Run with the project scientific environment (nibabel, NumPy, SciPy).
"""
from pathlib import Path
import csv
import hashlib
import json
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[1]
DATA = REPO.parents[1] / 'kaggle-outputs' / 'CT-pipeline'
OUT = REPO / 'reports/research/ct_evidence_audit_20261008'
MANIFEST = REPO / 'data/kaggle_uploads/pansegai_msd_ct_tumour_merged_protocol_v1/manifest.csv'
RAW = REPO / 'data/raw/Task07_Pancreas'
BASE = DATA / 'nnu-net/nnu-net-Merged'
TS = DATA / 'totalSeg-merged/pansegai_totalsegmentator/totalseg_msd_task07_764ec61364b4'
INPUTS = {}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    INPUTS[str(path)] = h.hexdigest()
    return h.hexdigest()


def rows(path):
    sha(path)
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def cropped(a, b):
    # One-voxel margin preserves binary-erosion surfaces at the crop boundary.
    locations = np.where(a | b)
    slices = tuple(slice(max(0, int(x.min()) - 1), min(a.shape[i], int(x.max()) + 2))
                   for i, x in enumerate(locations))
    return a[slices], b[slices]


def metrics(pred, ref, spacing):
    tp = int(np.count_nonzero(pred & ref))
    fp = int(np.count_nonzero(pred & ~ref))
    fn = int(np.count_nonzero(~pred & ref))
    unit = float(np.prod(spacing) / 1000)
    result = dict(dice=2 * tp / (2 * tp + fp + fn),
                  precision=tp / (tp + fp) if tp + fp else 0.,
                  recall=tp / (tp + fn), tp_voxels=tp, fp_voxels=fp, fn_voxels=fn,
                  fp_ml=fp * unit, fn_ml=fn * unit,
                  prediction_ml=(tp + fp) * unit, reference_ml=(tp + fn) * unit,
                  empty_prediction=not bool(pred.any()), complete_miss=tp == 0,
                  nsd=None, nsd_reason='NO_FROZEN_TOLERANCE')
    if not pred.any():
        result.update(hd95_mm=None, hd95_reason='EMPTY_PREDICTION', fn_farther_than_5mm_ml=fn * unit)
        return result
    a, b = cropped(pred, ref)
    sa, sb = a ^ ndi.binary_erosion(a), b ^ ndi.binary_erosion(b)
    to_ref = ndi.distance_transform_edt(~sb, sampling=spacing)
    to_pred = ndi.distance_transform_edt(~sa, sampling=spacing)
    result.update(hd95_mm=float(np.percentile(np.r_[to_ref[sa], to_pred[sb]], 95)),
                  hd95_reason='', fn_farther_than_5mm_ml=float(np.count_nonzero(b & ~a & (to_pred > 5))) * unit)
    return result


def interval(values, folds):
    rng = np.random.default_rng(20261008)
    groups = [np.where(folds == f)[0] for f in (0, 1, 2)]
    samples = np.empty(10000)
    for i in range(len(samples)):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups if len(g)])
        samples[i] = np.mean(values[idx])
    return np.percentile(samples, [2.5, 97.5]).tolist()


def main():
    if OUT.exists():
        raise FileExistsError(f'Refusing to overwrite audit evidence: {OUT}')
    manifest = rows(MANIFEST)
    # Only the following allowlist may be used to construct raw-data paths.
    development = {r['case_id']: r for r in manifest if r['role'] == 'development'}
    assert len(development) == 223
    old = {r['case_id']: r for r in rows(BASE / 'three_fold_analysis/all_oof_cases.csv')}
    ts_old = {r['case_id']: r for r in rows(TS / 'per_case_results.csv')}
    assert set(old) == set(ts_old) == set(development)
    contracts = []
    for fold in (0, 1, 2):
        bundle = BASE / f'fold{fold}/pansegai_nnunet_training/pansegai_pancreas_tumour_union_ct_v1'
        contract_path = bundle / f'fold_{fold}_run_contract.json'
        sha(contract_path)
        contract = json.loads(contract_path.read_text())
        model = bundle / 'Dataset901_MSDTask07CT/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres'
        plan_hash = sha(model / 'plans.json')
        checkpoint_hash = sha(model / f'fold_{fold}/checkpoint_final.pth')
        summary_hash = sha(model / f'fold_{fold}/validation/summary.json')
        assert checkpoint_hash == contract['checkpoint_final_sha256']
        assert summary_hash == contract['validation_summary_sha256']
        assert contract['frozen_manifest_sha256'] == INPUTS[str(MANIFEST)]
        expected = {c for c, r in development.items() if int(r['cv_fold']) == fold}
        actual = {p.name.removesuffix('.nii.gz') for p in (model / f'fold_{fold}/validation').glob('*.nii.gz')}
        assert actual == expected
        contracts.append(dict(fold=fold, validation_cases=len(actual), plans_sha256=plan_hash,
                              checkpoint_sha256=checkpoint_hash, summary_sha256=summary_hash,
                              recorded_contract=contract))
    results = []
    for index, (case, frozen) in enumerate(sorted(development.items()), 1):
        fold = int(frozen['cv_fold'])
        raw_path = RAW / f'labelsTr/{case}.nii.gz'
        assert sha(raw_path) == frozen['mask_sha256'], f'Source mask changed: {case}'
        reference = nib.load(str(raw_path))
        labels = np.asarray(reference.dataobj)
        assert labels.ndim == 3 and np.isin(labels, [0, 1, 2]).all()
        ref = np.isin(labels, [1, 2])
        assert ref.any(), f'Empty reference needs an explicit policy: {case}'
        spacing = nib.affines.voxel_sizes(reference.affine)
        predictions = {}
        for name, path in [('nnunet', BASE / f'fold{fold}' / old[case]['prediction_relative_path']),
                           ('totalseg', TS / f'predictions/{case}/pancreas.nii.gz')]:
            prediction_hash = sha(path)
            if name == 'nnunet':
                assert prediction_hash == old[case]['prediction_sha256']
            image = nib.load(str(path))
            assert image.shape == reference.shape and np.allclose(image.affine, reference.affine, atol=1e-5, rtol=0), (case, name, 'geometry')
            values = np.asarray(image.dataobj)
            assert np.isin(values, [0, 1]).all(), (case, name, 'nonbinary')
            predictions[name] = values == 1
        record = dict(case_id=case, fold=fold, split_unit_id=frozen['split_unit_id'],
                      spacing_x_mm=float(spacing[0]), spacing_y_mm=float(spacing[1]), spacing_z_mm=float(spacing[2]),
                      anisotropy=float(max(spacing) / min(spacing)), slice_count=labels.shape[2],
                      tumour_fraction=float(np.count_nonzero(labels == 2) / ref.sum()),
                      acquisition_metadata='CENTRE_SCANNER_PHASE_UNVERIFIED')
        for name, pred in predictions.items():
            calculated = metrics(pred, ref, spacing)
            saved_dice = old[case]['dice'] if name == 'nnunet' else ts_old[case]['dice_primary']
            assert np.isclose(calculated['dice'], float(saved_dice), atol=1e-9), (case, name, 'dice mismatch')
            historical_keys = ('tp_voxels', 'fp_voxels', 'fn_voxels') if name == 'nnunet' else ('true_positive_voxels', 'false_positive_voxels', 'false_negative_voxels')
            historical_row = old[case] if name == 'nnunet' else ts_old[case]
            for key, historical_key in zip(('tp_voxels', 'fp_voxels', 'fn_voxels'), historical_keys):
                assert calculated[key] == float(historical_row[historical_key]), (case, name, key)
            record.update({f'{name}_{key}': value for key, value in calculated.items()})
        record['totalseg_saved_hd95_mm'] = float(ts_old[case]['hd95_primary_mm'])
        record['paired_dice_change'] = record['nnunet_dice'] - record['totalseg_dice']
        # Prospective use requires cross-fitted selection; this is exploration only.
        lab, count = ndi.label(predictions['nnunet'])
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        biggest = lab == sizes.argmax()
        tp = np.count_nonzero(biggest & ref); fp = np.count_nonzero(biggest & ~ref); fn = np.count_nonzero(~biggest & ref)
        record['components_6neighbour'] = int(count)
        record['exploratory_lcc_dice_change'] = float(2 * tp / (2 * tp + fp + fn) - record['nnunet_dice'])
        record['exploratory_lcc_tp_removed_ml'] = float(np.count_nonzero(predictions['nnunet'] & ~biggest & ref) * np.prod(spacing) / 1000)
        results.append(record)
        if index % 20 == 0:
            print(f'Verified development case {index}/223', flush=True)
    OUT.mkdir(parents=True)
    with (OUT / 'development_case_audit.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys()); writer.writeheader(); writer.writerows(results)
    folds = np.array([r['fold'] for r in results])
    summary = dict(cases=223, locked_label_files_read=0, contracts=contracts,
                   ci_method='10,000 paired case bootstrap resamples stratified by frozen fold; conditional on trained models; not patient-linkage or retraining uncertainty',
                   nsd_status='No approved tolerance; not calculated', models={})
    for name in ('nnunet', 'totalseg'):
        summary['models'][name] = {key: float(np.mean([r[f'{name}_{key}'] for r in results]))
                                  for key in ('dice', 'hd95_mm', 'precision', 'recall', 'fp_ml', 'fn_ml')}
        summary['models'][name].update(dice_below_07=sum(r[f'{name}_dice'] < .7 for r in results),
                                       dice_below_05=sum(r[f'{name}_dice'] < .5 for r in results),
                                       complete_misses=sum(r[f'{name}_complete_miss'] for r in results))
    for metric in ('dice', 'hd95_mm', 'fp_ml', 'fn_ml', 'recall', 'precision'):
        delta = np.array([r[f'nnunet_{metric}'] - r[f'totalseg_{metric}'] for r in results])
        summary[f'paired_{metric}'] = dict(mean=float(delta.mean()), conditional_ci95=interval(delta, folds), improved=int((delta > 0).sum()) if metric in ('dice', 'precision', 'recall') else int((delta < 0).sum()))
    changes = np.array([r['exploratory_lcc_dice_change'] for r in results])
    summary['exploratory_lcc'] = dict(mean_dice_change=float(changes.mean()), improved=int((changes > 1e-9).sum()), harmed=int((changes < -1e-9).sum()), harmed_gt_001=int((changes < -.01).sum()), worst_change=float(changes.min()), not_validated_policy=True)
    summary['totalseg_hd95_reproduction_max_abs_error_mm'] = max(abs(r['totalseg_hd95_mm'] - r['totalseg_saved_hd95_mm']) for r in results)
    (OUT / 'audit_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUT / 'input_sha256.json').write_text(json.dumps(INPUTS, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'contracts'}, indent=2))


if __name__ == '__main__':
    main()
