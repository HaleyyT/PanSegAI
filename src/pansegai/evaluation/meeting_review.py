"""Descriptive MRI development review; keeps the primary cohort and references intact."""
from __future__ import annotations
import math
import numpy as np

MRI_FLAGS = frozenset({'MCF_0071', 'MCF_0168', 'AHN_0001'})
METRICS = ('dice', 'iou', 'recall', 'precision', 'hd95_mm', 'false_positive_ml', 'false_negative_ml')
HIGHER_BETTER = frozenset({'dice', 'iou', 'recall', 'precision'})
ARMS = ('nnunet', 'totalsegmentator')


def finite(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def distribution(rows, arm, metric):
    ranked = [(r['case_id'], r[arm][metric]) for r in rows if r[arm][metric] is not None]
    values = np.array([value for _, value in ranked], dtype=float)
    ranked.sort(key=lambda pair: (pair[1], pair[0]), reverse=metric in HIGHER_BETTER)
    def cases(items):
        return [{'case_id': case, 'value': value, 'flagged_reference': case in MRI_FLAGS} for case, value in items]
    return {
        'n_expected': len(rows), 'n_defined': len(values), 'n_undefined': len(rows)-len(values),
        'mean': float(values.mean()) if len(values) else None,
        'median': float(np.median(values)) if len(values) else None,
        'std': float(values.std(ddof=1)) if len(values)>1 else None,
        'quantiles_0_5_25_50_75_95_100': np.percentile(values, [0,5,25,50,75,95,100]).tolist() if len(values) else [],
        'direction': 'higher_is_better' if metric in HIGHER_BETTER else 'lower_is_better',
        'best': cases(ranked[:5]), 'worst': cases(list(reversed(ranked[-5:]))),
    }


def cohort_report(rows):
    result = {'n': len(rows), 'arms': {}, 'paired_nnunet_minus_totalsegmentator': {}}
    for arm in ARMS:
        result['arms'][arm] = {metric: distribution(rows, arm, metric) for metric in METRICS}
        result['arms'][arm]['empty_predictions'] = sum(bool(r[arm]['prediction_empty']) for r in rows)
    for metric in METRICS:
        defined = [(r['case_id'], r['nnunet'][metric]-r['totalsegmentator'][metric]) for r in rows if all(r[a][metric] is not None for a in ARMS)]
        direction = 1 if metric in HIGHER_BETTER else -1
        result['paired_nnunet_minus_totalsegmentator'][metric] = {
            'n_expected': len(rows), 'n_defined': len(defined), 'n_undefined': len(rows)-len(defined),
            'mean_delta': float(np.mean([v for _,v in defined])) if defined else None,
            'nnunet_better': sum(v*direction>0 for _,v in defined),
            'nnunet_worse': sum(v*direction<0 for _,v in defined),
            'equal': sum(v==0 for _,v in defined),
        }
    return result


def build_mri_review(records, expected_folds):
    """Use a separately frozen membership map; reject duplicates, missing or wrong-fold cases."""
    ids = [r['case_id'] for r in records]
    if len(ids)!=len(set(ids)) or set(ids)!=set(expected_folds):
        raise ValueError('Exact frozen development membership required; duplicates, missing or extra cases refused.')
    if not MRI_FLAGS <= set(ids):
        raise ValueError('Full-cohort sensitivity review requires all three named reference flags.')
    rows = []
    for r in records:
        if int(r['fold'])!=int(expected_folds[r['case_id']]):
            raise ValueError('OOF fold mismatch: '+r['case_id'])
        item = {'case_id': r['case_id'], 'fold': int(r['fold']), 'centre': r['centre'],
                'excluded_in_sensitivity_only': r['case_id'] in MRI_FLAGS}
        for arm in ARMS:
            source = r[arm]
            dice = finite(source['dice'])
            if dice is not None and not 0<=dice<=1:
                raise ValueError('Invalid Dice')
            item[arm] = {metric: finite(source.get(metric)) for metric in METRICS if metric!='iou'}
            item[arm]['iou'] = dice/(2-dice) if dice is not None else None
            for metric in ('recall','precision'):
                value=item[arm][metric]
                if value is not None and not 0<=value<=1:raise ValueError('Invalid bounded metric')
            for metric in ('hd95_mm','false_positive_ml','false_negative_ml'):
                value=item[arm][metric]
                if value is not None and value<0:raise ValueError('Invalid distance/volume')
            item[arm]['prediction_empty'] = bool(source['prediction_empty'])
        rows.append(item)
    rows.sort(key=lambda r:r['case_id'])
    sensitivity = [r for r in rows if not r['excluded_in_sensitivity_only']]
    report = {
        'schema_version': 1, 'scope': 'SAVED_MRI_DEVELOPMENT_OOF_DESCRIPTIVE_REVIEW',
        'primary': cohort_report(rows), 'sensitivity_excluding_three_flags': cohort_report(sensitivity),
        'excluded_in_sensitivity_only': sorted(MRI_FLAGS),
        'by_fold_primary': {str(f):cohort_report([r for r in rows if r['fold']==f]) for f in sorted({r['fold'] for r in rows})},
        'by_source_primary': {s:cohort_report([r for r in rows if r['centre']==s]) for s in sorted({r['centre'] for r in rows})},
        'policy': 'Original masks unchanged. Primary includes all cases; sensitivity excludes exactly the three client-named flags. Sensitivity is not a replacement endpoint or promotion gate.',
        'interpretation': 'Different cohort composition is not model improvement. Known-source development comparison; no verified patient independence, external generalisation, clinical acceptance or new training result.',
        'runtime_policy': 'CPU runtime is the client-facing measure. Existing GPU evaluation timing is not substituted for CPU. A one-case technical CPU result is not a representative speed benchmark.',
        'gate_policy': 'Existing prespecified engineering gates remain unchanged; this report does not select a metric priority or alter candidate decisions.',
        'cases': rows,
    }
    return report
