import argparse,csv,hashlib,importlib.metadata,inspect,json,os,random,shutil,subprocess,sys,time

from pathlib import Path

import numpy as np

from metrics import require,sha,score,summarise

HERE=Path(__file__).resolve().parent

PROTOCOL=json.loads((HERE/'protocol.json').read_text())

def inventory(root):
    return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.name!='handoff.json'}

def anchors():
    for name,h in PROTOCOL['anchor_hashes'].items():require(sha(HERE/'anchors'/name)==h,'Anchor changed: '+name)
    splits=json.loads((HERE/'anchors/splits_final.json').read_text());fold=PROTOCOL['fold'];require(type(fold) is int and fold == 0,'Planar pilot requires frozen fold 0');split=splits[fold]
    require(len(split['train'])==200 and len(split['val'])==100 and not set(split['train'])&set(split['val']),'Bad frozen split')
    with (HERE/'anchors/manifest.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    dev={r['derived_case_id'] for r in rows if r['dataset_role']=='DEVELOPMENT' and r['technical_disposition'] in {'ELIGIBLE','ELIGIBLE_WITH_FLAG'} and r['manifest_status']=='FROZEN'}
    require(dev==set(split['train'])|set(split['val']),'Unexpected development membership')
    require({r['derived_case_id'] for r in rows if r['cv_fold']==str(fold) and r['derived_case_id'] in dev}==set(split['val']),'Confirmation fold manifest/split mismatch')
    return split

def discover_source(input_root):
    h=PROTOCOL['anchor_hashes']['mri_preprocessing_contract.json']
    # Stage A also contains the frozen contract in its code anchors. That copy
    # is evidence, not a preprocessing dataset. Only structural dataset roots
    # enter discovery; source() still verifies every sealed byte below.
    candidates=[p.parent for p in input_root.rglob('mri_preprocessing_contract.json')
                if sha(p)==h and (p.parent/'nnUNet_preprocessed/Dataset902_PanSegAIMRIT2').is_dir()]
    require(len(candidates)==1,'Attach exactly one frozen MRI preprocessing dataset root; code-anchor copies are not dataset roots. Found '+str(len(candidates)))
    return candidates[0]

def source(input_root):
    root=discover_source(input_root)
    require(sha(root/'artifact_integrity.json')==PROTOCOL['anchor_hashes']['artifact_integrity.json'],'Acquisition seal changed')
    seal=json.loads((root/'artifact_integrity.json').read_text())
    print('SOURCE_AUDIT_BEGIN',len(seal),'sealed files',flush=True)
    for index,(rel,digest) in enumerate(seal.items(),1):
        p=(root/rel).resolve()
        require(not Path(rel).is_absolute() and p.is_relative_to(root.resolve()),'Unsafe input seal path')
        require(p.is_file() and sha(p)==digest,'Missing or changed frozen source: '+rel)
        if index==1 or index%50==0 or index==len(seal):print('SOURCE_AUDIT_PROGRESS',index,'/',len(seal),rel,flush=True)
    dataset=root/'nnUNet_preprocessed/Dataset902_PanSegAIMRIT2'
    for name in ['splits_final.json','dataset.json','nnUNetPlans.json']:
        require(sha(dataset/name)==PROTOCOL['anchor_hashes'][name],'Preprocessing config changed: '+name)
    plans=json.loads((dataset/'nnUNetPlans.json').read_text());arrays=dataset/plans['configurations']['3d_fullres']['data_identifier']
    split=anchors(); all_ids=set(split['train'])|set(split['val'])
    for suffix in ['.pkl','.b2nd','_seg.b2nd']:
        ids={p.name.removesuffix(suffix) for p in arrays.glob('*'+suffix) if suffix!='.b2nd' or not p.name.endswith('_seg.b2nd')}
        require(ids==all_ids,'Preprocessed payload has missing/extra cases: '+suffix)
    return root,dataset

def gate(rows):
    g=PROTOCOL['promotion_gate'];expected=set(anchors()['val'])
    if len(rows)!=100 or {r['case_id'] for r in rows}!=expected or any(r.get('status')!='OK' for r in rows):return {'status':'NOT_EVALUABLE','reason':'Missing, failed or duplicate paired case'}
    keys=['dice','recall','precision','hd95_mm']
    if any(r[a][k] is None or not np.isfinite(r[a][k]) for r in rows for a in ['control','candidate'] for k in keys):return {'status':'NOT_EVALUABLE','reason':'Undefined/nonfinite guardrail; preserve all outcomes'}
    delta={k:float(np.mean([r['candidate'][k]-r['control'][k] for r in rows])) for k in keys}
    sources=sorted({r['source'] for r in rows});by_source={s:float(np.mean([r['candidate']['dice']-r['control']['dice'] for r in rows if r['source']==s])) for s in sources}
    empty_delta=sum(r['candidate']['prediction_empty']-r['control']['prediction_empty'] for r in rows)
    passed=delta['dice']>=g['mean_paired_dice_delta_min'] and delta['recall']>=g['mean_recall_delta_min'] and delta['precision']>=g['mean_precision_delta_min'] and np.mean(list(by_source.values()))>=g['macro_source_dice_delta_min'] and delta['hd95_mm']<=g['mean_hd95_increase_mm_max'] and min(by_source.values())>=g['any_source_mean_dice_delta_min'] and empty_delta<=g['additional_empty_predictions_max']
    return {'status':'ADVANCE_TO_REPLICATION' if passed else 'DO_NOT_ADVANCE','mean_paired_deltas':delta,'source_mean_dice_deltas':by_source,'macro_source_dice_delta':float(np.mean(list(by_source.values()))),'additional_empty_predictions':int(empty_delta),'scope':PROTOCOL['gate_scope']}
