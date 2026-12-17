"""Common evaluator and paired development-only decision gate."""
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from preflight import HERE, readcsv, require, sha
from fingerprints import content_hash_3d, geometry_digest
from pansegai.evaluation import evaluator as ev
from pansegai.evaluation.generalisation import hd95_mm

def bounded_hd95(a,b,spacing):
    u = a|b
    if not u.any():
        return hd95_mm(a,b,spacing)
    slices = []
    for axis in range(3):
        loc = np.flatnonzero(u.any(axis=tuple(i for i in range(3) if i!=axis)))
        slices.append(slice(max(0,int(loc[0])-1), min(a.shape[axis],int(loc[-1])+2)))
    return hd95_mm(a[tuple(slices)], b[tuple(slices)], spacing)

def discover_references(input_root, ids):
    expected = {r['case_id']:r for r in readcsv(HERE/'anchors/development_fingerprints.csv')}
    candidates = []
    for folder in Path(input_root).rglob('labelsTr'):
        paths = list(folder.glob('*.nii')) + list(folder.glob('*.nii.gz'))
        by_id = {p.name.removesuffix('.gz').removesuffix('.nii'):p for p in paths}
        if set(by_id) == set(expected) and len(paths)==223:
            # Derived binary labels share IDs: only canonical raw labels qualify.
            first = sorted(ids)[0]; img = nib.load(by_id[first])
            if content_hash_3d(img,'mask') == expected[first]['mask_content_hash']:
                candidates.append(by_id)
    require(len(candidates)==1, 'Attach the original development dataset haleyyt/pansegai-msd-devonly-union-v1 exactly once')
    refs = candidates[0]; audit=[]
    for case in ids:
        img = nib.load(refs[case]); fp=expected[case]
        require(content_hash_3d(img,'mask') == fp['mask_content_hash'], case+' canonical reference content mismatch')
        require(geometry_digest(img) == fp['mask_geometry_digest'], case+' reference geometry mismatch')
        audit.append({'case_id':case,'path':str(refs[case]),'sha256':sha(refs[case])})
    return refs,audit

def paired_gate(rows):
    protocol=json.loads((HERE/'protocol.json').read_text())
    expected=set(protocol['fixed_low_recall_group']['ids'])
    ids=[r.get('case_id') for r in rows]
    frozen=set(__import__('preflight').expected_splits(readcsv(HERE/'anchors/manifest.csv'))[0]['val'])
    result={'scope':'75-case CT_TTA_PLANAR fold-0 development loss pilot; not final-test evidence', 'metrics':{}}
    if len(ids)!=75 or set(ids)!=frozen or len(set(ids))!=75:
        return {**result,'status':'NOT_EVALUABLE','reason':'Exact frozen 75-case accounting required'}
    for key in ['dice','hd95_mm','false_positive_volume_ml','recall']:
        try:
            a=np.array([r['control_'+key] for r in rows],dtype=float)
            b=np.array([r['candidate_'+key] for r in rows],dtype=float)
        except (KeyError,TypeError,ValueError):
            return {**result,'status':'NOT_EVALUABLE','reason':'Missing endpoint; retain every failure'}
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return {**result,'status':'NOT_EVALUABLE','reason':'Non-finite endpoint; retain every failure'}
        delta=b-a; rng=np.random.default_rng(20260928)
        means=delta[rng.integers(0,len(delta),size=(2000,len(delta)))].mean(axis=1)
        result['metrics'][key]={'control_mean':float(a.mean()),'candidate_mean':float(b.mean()),'candidate_minus_control':float(delta.mean()),'paired_95_ci':np.quantile(means,[.025,.975]).tolist()}
    for r in rows:
        if r.get('control_status','SUCCESS') not in {'SUCCESS','EMPTY_PREDICTION','BOTH_EMPTY'} or r.get('candidate_status','SUCCESS') not in {'SUCCESS','EMPTY_PREDICTION','BOTH_EMPTY'}:
            return {**result,'status':'NOT_EVALUABLE','reason':'Failed endpoint retained'}
    tail=[r['candidate_recall']-r['control_recall'] for r in rows if r['case_id'] in expected]
    require(len(tail)==19,'Frozen low-recall group changed')
    result['fixed_low_recall_group']={'n':len(tail),'mean_recall_change':float(np.mean(tail))}
    d={k:result['metrics'][k]['candidate_minus_control'] for k in result['metrics']}
    g=protocol['gate']
    result['checks']={'dice_gain_at_least_0_005':d['dice']>=g['mean_dice_change_min'],
        'recall_gain_at_least_0_005':d['recall']>=g['mean_recall_change_min'],
        'fp_volume_not_worse':d['false_positive_volume_ml']<=g['mean_false_positive_volume_ml_change_max'],
        'mean_hd95_not_worse':d['hd95_mm']<=g['mean_hd95_mm_change_max'],
        'fixed_low_recall_group_not_worse':float(np.mean(tail))>=g['fixed_low_recall_group_mean_recall_change_min']}
    result['status']='ADVANCE_TO_REPLICATION' if all(result['checks'].values()) else 'DO_NOT_ADVANCE'
    result['interpretation']='Fixed engineering screen, not clinical acceptance or proof of superiority; inspect confidence intervals and individual failures'
    return result

def run(out):
    out=Path(out); cfg=json.loads((out/'experiment_config.json').read_text()); pre=json.loads((out/'preflight.json').read_text())
    ids=pre['validation_ids']; require(len(ids)==75 and len(set(ids))==75,'Expected complete fold 0')
    refs,audit=discover_references(cfg['input_root'],ids)
    (out/'reference_audit.json').write_text(json.dumps(audit,indent=2))
    manifest={r['case_id']:r for r in readcsv(HERE/'anchors/manifest.csv')}
    records={}; inits={}; hashes={}
    ev.hd95_mm=bounded_hd95
    for arm in ('control','candidate'):
        rec=json.loads((out/f'{arm}_completed.json').read_text()); inits[arm]=rec['initial_state_sha256']
        run_dir=Path(rec['run_dir']); folder=run_dir/'validation'
        preds=list(folder.glob('*.nii'))+list(folder.glob('*.nii.gz'))
        by_id={p.name.removesuffix('.gz').removesuffix('.nii'):p for p in preds}
        require(set(by_id)==set(ids) and len(preds)==75,arm+' validation membership mismatch')
        require((run_dir/'checkpoint_final.pth').is_file(),'Final checkpoint missing')
        provenance={'model_name':arm,'model_version':rec['trainer'],'prediction_run_id':out.name,
                    'target_mapping_version':'pansegai_pancreas_tumour_union_ct_v1', 'checkpoint_id':'checkpoint_final',
                    'split_version':'frozen_manifest_'+pre['manifest_sha256'], 'evaluation_version':'shared_evaluator_bounded_equivalent_v1',
                    'git_commit':cfg['source_repository_commit']}
        metrics=[]; extra={}; hashes[arm]={'checkpoint_final_sha256':sha(run_dir/'checkpoint_final.pth'),'predictions':{}}
        for i,case in enumerate(ids):
            pimg=nib.load(by_id[case]); p=np.asanyarray(pimg.dataobj)
            require(set(np.unique(p)) <= {0,1},case+' prediction must be binary')
            row={**manifest[case],'prediction_fold':0,'prediction_path':str(by_id[case]),'ground_truth_path':str(refs[case])}
            m=ev.evaluate_case(row,predictions_dir=Path('.'),references_dir=Path('.'),mapping={0:0,1:1,2:1},affine_tolerance=1e-5,provenance=provenance)
            metrics.append(m)
            if m['evaluation_status'] in {'SUCCESS','EMPTY_PREDICTION','BOTH_EMPTY'}:
                r=np.asanyarray(nib.load(refs[case]).dataobj)>0; pb=p>0
                tp=int(np.count_nonzero(pb&r)); denom=int(r.sum())
                extra[case]=float(tp/denom) if denom else None
            else:
                extra[case]=None
            hashes[arm]['predictions'][case]=sha(by_id[case])
            print(f'Evaluated {arm}: {i+1}/75',flush=True)
        ev.write_evaluation_run(metrics,out/'evaluation'/arm,provenance=provenance)
        records[arm]={m['case_id']:{**m,'recall':extra[m['case_id']]} for m in metrics}
    require(inits['control']==inits['candidate'],'Starting weights differ: paired comparison rejected')
    paired=[]
    for case in ids:
        row={'case_id':case}
        for arm in records:
            for key in ['dice','hd95_mm','false_positive_volume_ml','recall']:
                row[arm+'_'+key]=records[arm][case].get(key)
            row[arm+'_status']=records[arm][case]['evaluation_status']
        paired.append(row)
    import csv
    with (out/'paired_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    (out/'output_hashes.json').write_text(json.dumps(hashes,indent=2))
    gate=paired_gate(paired)
    (out/'pilot_decision.json').write_text(json.dumps(gate,indent=2,allow_nan=False))
    print(json.dumps(gate,indent=2))
    return gate
