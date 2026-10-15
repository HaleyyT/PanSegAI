"""Reproducible development-only client review from existing, traceable results."""
from pathlib import Path
import csv,json,math
import numpy as np
from .acceptance import digest

TARGET='pansegai_pancreas_tumour_union_ct_v1'

def records(path):
    with Path(path).open(newline='') as stream:rows=list(csv.DictReader(stream))
    result={row['case_id']:row for row in rows}
    if len(result)!=len(rows):raise ValueError('Duplicate case IDs in '+str(path))
    return result

def finite(value):
    try:x=float(value)
    except (TypeError,ValueError):return None
    return x if math.isfinite(x) else None

def summarize(rows,key):
    values=[finite(r.get(key)) if r.get('status', 'SUCCESS') == 'SUCCESS' else None for r in rows];valid=[x for x in values if x is not None]
    return {'n_expected':len(values),'n_defined':len(valid),'n_undefined':len(values)-len(valid),'mean':float(np.mean(valid)) if valid else None,'median':float(np.median(valid)) if valid else None}

def build_development_review(*,baseline_path,covariates_path,manifest_path,totalseg_root=None):
    baseline=records(baseline_path);covariates=records(covariates_path);manifest=records(manifest_path)
    eligible={k:v for k,v in manifest.items() if v.get('role')=='development' and v.get('manifest_status')=='FROZEN' and v.get('target_mapping_version')==TARGET}
    if not eligible or set(baseline)!=set(eligible):raise ValueError('Baseline membership must exactly match frozen union-target development cases; no locked/external cases.')
    if not set(baseline)<=set(covariates):raise ValueError('Missing case covariates.')
    joined=[]
    for case,row in baseline.items():
        if row.get('fold')!=eligible[case].get('cv_fold'):raise ValueError('Fold mismatch: '+case)
        c=covariates[case]
        if finite(c.get('tumour_fraction_union')) is None or finite(c.get('anisotropy')) is None:raise ValueError('Missing tumour/anisotropy covariate: '+case)
        if not 0<=float(c['tumour_fraction_union'])<=1 or float(c['anisotropy'])<=0:raise ValueError('Invalid covariate: '+case)
        joined.append({'case_id':case,'fold':row['fold'],'status':row['candidate_status'],'dice':row['candidate_dice'],'recall':row['candidate_recall'],'hd95_mm':row['candidate_hd95_mm'],
            'false_positive_volume_ml':row['candidate_false_positive_volume_ml'],'tumour_fraction_union':c['tumour_fraction_union'],'anisotropy':c['anisotropy'],
            # The same historical TS prediction is scored under union and label1;
            # these fields must not be confused with different-model outputs.
            'historical_ts_union_dice':c.get('unmerged_union_dice'),'historical_ts_label1_dice':c.get('unmerged_primary_dice')})
    strata={}
    for label,selection in [('anisotropy_le3',lambda r:float(r['anisotropy'])<=3),('anisotropy_gt3',lambda r:float(r['anisotropy'])>3),('tumour_fraction_le0.10',lambda r:float(r['tumour_fraction_union'])<=.1),('tumour_fraction_gt0.10',lambda r:float(r['tumour_fraction_union'])>.1)]:
        group=[r for r in joined if selection(r)]
        strata[label]={'metrics':{key:summarize(group,key) for key in ['dice','recall','hd95_mm','false_positive_volume_ml']},'status_counts':{s:sum(r['status']==s for r in group) for s in sorted({r['status'] for r in group})}}
    report={'schema_version':1,'scope':'descriptive scan-level development analysis; not external, final-test or causal evidence','target_mapping_version':TARGET,
        'n_development':len(joined),'inference_epochs':200,'folds':sorted({r['fold'] for r in joined}),
        'source_hashes':{str(p):digest(Path(p)) for p in [baseline_path,covariates_path,manifest_path]},
        'strata_rule':'Exploratory fixed anisotropy>3 and tumour fraction>0.10; no post-hoc model-selection gate or patient-level confidence claim',
        'strata':strata,'status_counts':{s:sum(r['status']==s for r in joined) for s in sorted({r['status'] for r in joined})},
        'historical_same_prediction_target_effect':{'union':summarize(joined,'historical_ts_union_dice'),'label1':summarize(joined,'historical_ts_label1_dice'),'note':'Same historical pretrained prediction, two reference definitions. No training or model improvement.'}}
    if totalseg_root is not None:
        root=Path(totalseg_root);binding_path=root/'run_binding.json';binding=json.loads(binding_path.read_text());plan=binding['plan']
        if plan.get('target_mapping_version')!=TARGET or plan.get('status')!='FROZEN_BY_OPERATOR':raise ValueError('TotalSegmentator binding must be frozen and union-target.')
        ids=[r['case_id'] for r in binding['inputs']]
        if len(ids)!=len(set(ids)) or not set(ids)<=set(eligible):raise ValueError('TotalSegmentator includes duplicate/non-development cases.')
        if plan.get('package_version')!='2.18.0':raise ValueError('Unexpected TotalSegmentator version.')
        comparison=[]
        for case in ids:
            record=json.loads((root/case/'case.json').read_text())
            if record['case_id']!=case or record['binding_sha256']!=digest(binding_path):raise ValueError('Case binding differs: '+case)
            for name,h in record.get('artifacts',{}).items():
                path=(root/case/name).resolve()
                if not path.is_relative_to((root/case).resolve()) or digest(path)!=h:raise ValueError('Changed comparator artifact: '+case)
            metric=record.get('metrics',{});row=baseline[case]
            if metric and (metric.get('role')!='development' or str(metric.get('cv_fold'))!=row['fold']):raise ValueError('Comparator role/fold mismatch: '+case)
            pair={'case_id':case,'nnunet_status':row['candidate_status'],'totalsegmentator_status':record['status']}
            for key in ['dice','recall','hd95_mm','false_positive_volume_ml']:
                a=finite(row.get('candidate_'+key)) if row['candidate_status']=='SUCCESS' else None
                b=finite(metric.get(key)) if record['status']=='SUCCESS' else None
                pair['nnunet_'+key]=a;pair['totalsegmentator_'+key]=b
                pair['delta_'+key]=b-a if a is not None and b is not None and record['status']=='SUCCESS' and row['candidate_status']=='SUCCESS' else None
            comparison.append(pair)
        report['totalsegmentator_paired']={'n_expected':len(ids),'binding_sha256':digest(binding_path),'package_version':plan['package_version'],'task':plan['task'],
            'training_exposure':plan['training_exposure'],'weight_asset_count':len(binding['runtime']['weight_assets']),
            'status_counts':{s:sum(r['totalsegmentator_status']==s for r in comparison) for s in sorted({r['totalsegmentator_status'] for r in comparison})},
            'metrics':{key:{'nnunet':summarize(comparison,'nnunet_'+key),'totalsegmentator':summarize(comparison,'totalsegmentator_'+key),'paired_delta_TS_minus_nnunet':summarize(comparison,'delta_'+key)} for key in ['dice','recall','hd95_mm','false_positive_volume_ml']},
            'interpretation':'Same-case development comparison; unknown pretrained overlap; unmatched compute budgets; no independent-generalisation or speed superiority claim.'}
        report['paired_rows']=comparison
    return report,joined
