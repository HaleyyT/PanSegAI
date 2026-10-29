"""Policy lineage, immutable membership and deployment adapter regression checks."""
import json
from pathlib import Path
from types import SimpleNamespace
import nibabel as nib
import numpy as np
import pytest
from test_mri_review import bundle, sha
from test_mri_release import release
from pansegai.inference import mri_release as runtime
from pansegai.inference.backends import BackendResult

ORIGINAL_PREDICT=runtime.MRIReleaseBackend.predict


def add_lineage(release):
    policy=json.loads(release.policy.read_text())
    entries=[]
    for fold in range(3):
        path=release.root/f'lineage_{fold}.json'
        path.write_text(json.dumps({'fold':fold,'checkpoint_sha256':policy['checkpoint_sha256'][str(fold)],'split':{'train':['TRAIN'],'val':['VAL']}}))
        entries.append({'path':path.name,'sha256':sha(path)})
    policy['client_demo_cases']=[{'scope':'CLIENT_DEMONSTRATION_REPLAY','case_id':'DEMO','input_sha256':sha(release.bundle.image),'reference_sha256':'a'*64,'dataset':'synthetic','training_evidence':entries}]
    return policy


@pytest.mark.parametrize('kind', [None,'object','scope','single-fold','snapshot','demo-scope','case','hash','entry','escape','evidence-hash','split','fold','checkpoint','exposed','duplicate-fold'])
def test_release_policy_lineage_gates(release,kind):
    policy=add_lineage(release); demo=policy['client_demo_cases'][0]
    root=release.fold0
    if kind=='object':policy=[]
    elif kind=='scope':policy['scope']='OTHER'
    elif kind=='single-fold':root=release.root/'fold_1'
    elif kind=='snapshot':policy['snapshot_sha256']='wrong'
    elif kind=='demo-scope':demo['scope']='OTHER'
    elif kind=='case':demo['case_id']=''
    elif kind=='hash':demo['reference_sha256']='wrong'
    elif kind=='entry':demo['training_evidence'][0]['sha256']='wrong'
    elif kind=='escape':demo['training_evidence'][0]['path']='../escape.json'
    elif kind=='evidence-hash':demo['training_evidence'][0]['sha256']='a'*64
    elif kind in {'split','fold','checkpoint','exposed','duplicate-fold'}:
        path=release.root/demo['training_evidence'][0]['path'];value=json.loads(path.read_text())
        if kind=='split':value['split']={}
        elif kind=='fold':value['fold']=True
        elif kind=='checkpoint':value['checkpoint_sha256']='wrong'
        elif kind=='exposed':value['split']['train'].append('DEMO')
        else:
            value['fold']=1;value['checkpoint_sha256']=policy['checkpoint_sha256']['1']
        path.write_text(json.dumps(value));demo['training_evidence'][0]['sha256']=sha(path)
    release.policy.write_text(json.dumps(policy))
    if kind:
        message = {'object': 'must be an object', 'scope': 'Invalid MRI research-deployment policy',
            'single-fold': 'single-fold binding must be fold_0', 'snapshot': 'snapshot differs',
            'demo-scope': 'three original training-lineage records', 'case': 'recorded case ID',
            'hash': 'exact source hashes', 'entry': 'requires a path and SHA-256',
            'escape': 'must stay inside the handover', 'evidence-hash': 'training evidence hash mismatch',
            'split': 'explicit train/validation membership', 'fold': 'Invalid training fold',
            'checkpoint': 'does not identify these exact checkpoints',
            'exposed': 'was used in recorded training or validation',
            'duplicate-fold': 'all three folds exactly once'}[kind]
        with pytest.raises(ValueError, match=message):
            runtime.load_release_policy(release.policy,root)
    else:
        assert runtime.load_release_policy(release.policy,root)['client_demo_cases'][0]['case_id']=='DEMO'
        contract=json.loads((release.fold0/'mri_review_contract.json').read_text())
        report=runtime.classify_mri_upload(release.bundle.image,case_id='DEMO',protocol_manifest=release.bundle.manifest,contract=contract,strategy='single',policy_path=release.policy)
        assert report['mode']=='client_demo_replay'
        contract['frozen_manifest_sha256']='wrong'
        with pytest.raises(ValueError, match='protocol manifest hash differs'):
            runtime.classify_mri_upload(release.bundle.image,case_id='DEMO',protocol_manifest=release.bundle.manifest,contract=contract,strategy='single')


@pytest.mark.parametrize('strategy,cancel,tta', [('single',False,False),('ensemble',False,False),('ensemble',True,True)])
def test_actual_release_adapter_orchestration_with_synthetic_predictor(release,monkeypatch,strategy,cancel,tta):
    img=nib.load(release.bundle.image)
    def execute(argv,**kwargs):
        work=Path(argv[3]);nib.save(nib.Nifti1Image(np.zeros(img.shape,dtype=np.uint8),img.affine),work/'mask.nii.gz')
        (work/'backend.json').write_text('{"name":"synthetic"}')
        assert ('--disable-tta' in argv)==tta
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runtime.subprocess,'run',execute)
    monkeypatch.setattr(runtime.MRIReviewBackend,'predict',lambda *a,**kw:BackendResult(img,{'name':'synthetic'}))
    token=SimpleNamespace(run=execute,check=lambda:None) if cancel else None
    backend=runtime.MRIReleaseBackend(release.fold0,policy_path=release.policy,strategy=strategy,disable_tta=tta,cancellation=token)
    result=ORIGINAL_PREDICT(backend,img,device='cpu')
    assert result.provenance['inference_strategy']==strategy
    assert result.provenance['release_selection_pending'] is False
    assert result.provenance['release_policy_sha256']==sha(release.policy)
    with pytest.raises(ValueError, match='requires its recorded release policy'):
        runtime.MRIReleaseBackend(release.fold0)._load_contract()
    with pytest.raises(ValueError, match='strategy must be single or ensemble'):
        runtime.MRIReleaseBackend(release.fold0,policy_path=release.policy,strategy='invalid')._load_contract()
