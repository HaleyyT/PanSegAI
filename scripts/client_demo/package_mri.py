"""Package original MRI baseline assets; paths in the handover remain portable.

No training, model selection, source editing or new score-based case selection.
An explicitly named replay case must be absent from every fold's train AND val.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')


def package(*, fold_runs, preprocessing, image, reference, case_id, output, case_inventory, model_freeze):
    if output.exists(): raise ValueError('Handover folder already exists; use a new destination.')
    if len(fold_runs) != 3: raise ValueError('Supply all three original fold-run directories.')
    sources = []
    for run in fold_runs:
        training = json.loads((run/'mri_training_contract.json').read_text())
        if training['fold'] in [c['fold'] for _,c in sources]: raise ValueError('Duplicate fold.')
        if case_id in training['split']['train'] + training['split']['val']:
            raise ValueError('Replay case appeared in training or validation; choose a recorded held-out test case.')
        checkpoint = run/training['checkpoint']
        if sha(checkpoint) != training['checkpoint_sha256']: raise ValueError('Checkpoint hash mismatch.')
        sources.append((run, training))
    sources.sort(key=lambda item:item[1]['fold'])
    if [c['fold'] for _,c in sources] != [0,1,2]: raise ValueError('Folds must be 0,1,2.')
    freeze=json.loads(model_freeze.read_text())
    selected=next(m for m in freeze['models'] if m['model_id']=='nnunet_reference_mri')
    selected_hashes={a['sha256'] for a in selected['artifacts']}
    if freeze['status']!='FROZEN' or any(c['checkpoint_sha256'] not in selected_hashes for _,c in sources):
        raise ValueError('Original frozen model selection does not bind these checkpoints.')
    manifest = preprocessing/'frozen_protocol/manifest.csv'
    if not manifest.exists(): manifest = preprocessing/'frozen_protocol/protocol/manifest.csv'
    pre = preprocessing/'mri_preprocessing_contract.json'
    integrity = preprocessing/'artifact_integrity.json'
    for _,c in sources:
        if sha(manifest) != c['protocol_manifest_sha256'] or sha(pre) != c['preprocessing_contract_sha256']:
            raise ValueError('Preprocessing/protocol differs from the original training contract.')
    # Locked cases were deliberately absent from development preprocessing.
    # Bind the replay to the already completed final-run source inventory instead.
    with case_inventory.open(newline='') as f: rows=[r for r in csv.DictReader(f) if r['case_id']==case_id]
    if len(rows)!=1 or rows[0].get('status')!='SCORED' or sha(image)!=rows[0]['image_sha256'] or sha(reference)!=rows[0]['reference_sha256']:
        raise ValueError('Demo scan/reference do not match the recorded final-run source inventory.')
    output.mkdir(parents=True)
    evidence=output/'evidence';evidence.mkdir()
    shutil.copy2(case_inventory,evidence/'original_case_metrics.csv')
    shutil.copy2(model_freeze,evidence/'model_freeze.json')
    model=output/'models/Dataset902_PanSegAIMRIT2/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres'
    model.mkdir(parents=True)
    lineage=[];folds=[]
    for run,c in sources:
        checkpoint=run/c['checkpoint']; target=model/f"fold_{c['fold']}";target.mkdir()
        shutil.copy2(checkpoint,target/'checkpoint_final.pth')
        for name in ['plans.json','dataset.json']:
            source=checkpoint.parent.parent/name
            if (model/name).exists() and sha(model/name)!=sha(source):raise ValueError('Fold plans/datasets differ.')
            shutil.copy2(source,model/name)
        saved=evidence/f"training_fold_{c['fold']}.json";shutil.copy2(run/'mri_training_contract.json',saved)
        lineage.append({'path':str(saved.relative_to(output)).replace(os.sep,'/'),'sha256':sha(saved)})
        folds.append({'fold':c['fold'],'checkpoint_sha256':c['checkpoint_sha256']})
    if sha(model/'plans.json') not in selected_hashes or sha(model/'dataset.json') not in selected_hashes:
        raise ValueError('Model plans/dataset differ from the original pre-test freeze.')
    for source,name in [(manifest,'manifest.csv'),(pre,'preprocessing.json'),(integrity,'integrity.json')]:shutil.copy2(source,evidence/name)
    snapshot={'modality':'MRI_T2','target':{'mapping':{'0':0,'1':1}},'folds':folds,
        'plans_sha256':sha(model/'plans.json'),'dataset_sha256':sha(model/'dataset.json'),
        'protocol_manifest_sha256':sha(manifest),'preprocessing_contract_sha256':sha(pre)}
    write(evidence/'snapshot.json',snapshot)
    for _,c in sources:
        root=output/f"fold_{c['fold']}";root.mkdir()
        def rel(path):return os.path.relpath(path,root).replace(os.sep,'/')
        contract={'scope':'MRI_T2_DEVELOPMENT_REVIEW_ONLY','release_approved':False,
            'modality':'MRI_T2','target_mapping':{'0':0,'1':1},'target_mapping_version':c['target_version'],
            'fold':c['fold'],'trainer':c['trainer'],'planned_training_epochs':c['epochs'],
            'configuration':'3d_fullres','dataset_id':902,'plans_identifier':'nnUNetPlans',
            'checkpoint_path':rel(model/f"fold_{c['fold']}/checkpoint_final.pth"),
            'checkpoint_final_sha256':c['checkpoint_sha256'],'results_root':rel(output/'models'),
            'plans_sha256':sha(model/'plans.json'),'dataset_sha256':sha(model/'dataset.json'),
            'model_dataset_sha256':sha(model/'dataset.json'),'trained_dataset_path':rel(model/'dataset.json'),
            'snapshot_path':rel(evidence/'snapshot.json'),'snapshot_sha256':sha(evidence/'snapshot.json'),
            'preprocessing_contract_path':rel(evidence/'preprocessing.json'),'preprocessing_contract_sha256':sha(pre),
            'artifact_integrity_path':rel(evidence/'integrity.json'),'artifact_integrity_sha256':sha(integrity),
            'frozen_manifest_sha256':sha(manifest),'protocol_manifest_path':rel(evidence/'manifest.csv'),'review_cases':{}}
        write(root/'mri_review_contract.json',contract)
    demo=output/'demo';demo.mkdir()
    shutil.copy2(image,demo/'scan.nii.gz');shutil.copy2(reference,demo/'reference.nii.gz')
    write(demo/'scan.json',{'schema_version':1,'modality':'MRI_T2','input_sha256':sha(image),
        'case_id':case_id,'source':'Frozen PanSegData T2 acquisition/protocol metadata; not pixel-based classification.'})
    policy={'scope':'MRI_T2_RESEARCH_DEPLOYMENT','authority':'USER_DELEGATED_20261013','general_uploads':True,
        'default_strategy':'single','single_fold':0,'ensemble_rule':'equal_weight_native_grid_probability_mean',
        'target_mapping':{'0':0,'1':1},'checkpoint_sha256':{str(c['fold']):c['checkpoint_sha256'] for _,c in sources},
        'snapshot_sha256':sha(evidence/'snapshot.json'),
        'client_demo_cases':[{'scope':'CLIENT_DEMONSTRATION_REPLAY','case_id':case_id,'dataset':'PanSegData T2 locked internal replay',
            'input_sha256':sha(image),'reference_sha256':sha(reference),'training_evidence':lineage}]}
    write(output/'mri_release_policy.json',policy)
    write(output/'routes.json',{'schema_version':1,'default_modality':'MRI_T2','routes':{'MRI_T2':{
        'model_bundle':'fold_0','protocol_manifest':'evidence/manifest.csv','mri_release_policy':'mri_release_policy.json',
        'device':'cpu','disable_tta':False,'inference_strategy':'ensemble','preprocessing_workers':1,'export_workers':1}}})
    write(output/'handover.json',{'schema_version':1,'modality':'MRI_T2','case_id':case_id,
        'inference_recipe':'Original MRI100 folds0/1/2, probability mean, full TTA, no cleanup; CPU replay.',
        'source_manifest_sha256':sha(manifest),'files':{str(f.relative_to(output)).replace(os.sep,'/'):sha(f)
            for f in sorted(output.rglob('*')) if f.is_file()}})
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fold-run',type=Path,action='append',required=True)
    p.add_argument('--preprocessing',type=Path,required=True)
    p.add_argument('--image',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--case-id',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--case-inventory',type=Path,required=True,help='Original completed final-run case_metrics.csv; binds the replay source hashes.')
    p.add_argument('--model-freeze',type=Path,required=True,help='Original pre-test frozen model selection and inference recipe.')
    a=p.parse_args()
    try:print(package(fold_runs=a.fold_run,preprocessing=a.preprocessing,image=a.image,reference=a.reference,case_id=a.case_id,output=a.out,case_inventory=a.case_inventory,model_freeze=a.model_freeze))
    except (OSError,ValueError,KeyError) as exc:p.exit(2,f'Packaging refused: {exc}\n')


if __name__=='__main__':main()
