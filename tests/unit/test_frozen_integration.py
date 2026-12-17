"""Regression checks for integrating sealed single-checkpoint and viewer routes.

Synthetic fixtures bind their own test-only freeze identity; no real model
inference or release acceptance is claimed by these unit tests.
"""
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pansegai.cli.main import main
from pansegai.inference import frozen
from pansegai.inference.backends import BackendResult
from pansegai.web.app import create_fold2_app


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    root = tmp_path/'bundle'; root.mkdir()
    folder = root/'project_model/fold_1'; folder.mkdir(parents=True)
    (folder/'checkpoint_final.pth').write_bytes(b'synthetic fixture, not a model')
    (root/'project_model/plans.json').write_text('{}')
    (root/'project_model/dataset.json').write_text('{}')
    artifacts = [{'path':'/frozen/'+str(p.relative_to(root)).replace('\\','/'),'sha256':sha(p)} for p in sorted(root.rglob('*')) if p.is_file()]
    model = {'model_id':'test_mri_single','folds':[1],'model_folder':'/frozen/project_model',
        'checkpoint_name':'checkpoint_final.pth','postprocessing':'NONE',
        'target_version':'test_mri_binary','package_versions':{'torch':'test-cpu'},
        'runtime_profiles':{'cpu':{'torch':'test-cpu'},'cuda':{'torch':'test-cuda'}},
        'inference':{'probability_ensemble':'NONE_SINGLE_CHECKPOINT','tile_step_size':.5,'use_mirroring':True},
        'artifacts':artifacts}
    freeze = root/'model_freeze.json'; freeze.write_text(json.dumps({'status':'FROZEN','models':[model]}))
    (root/'frozen_model.json').write_text(json.dumps({'schema_version':1,'modality':'MRI_T2'}))
    monkeypatch.setitem(frozen.ACCEPTED,'MRI_T2',('test_mri_single',sha(freeze)))
    monkeypatch.setattr(frozen,'version',lambda name:'test-cpu')
    return root


def test_sealed_identity_runtime_and_tampering(sealed, monkeypatch):
    contract, _, _ = frozen.load_binding(sealed,check_runtime=True)
    assert contract['folds']==[1] and contract['inference_strategy']=='single'
    assert contract['runtime_profile']=='cpu'
    monkeypatch.setattr(frozen,'version',lambda name:'unapproved-version')
    with pytest.raises(ValueError,match='exact sealed'): frozen.load_binding(sealed,check_runtime=True)
    (sealed/'project_model/fold_1/checkpoint_final.pth').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='missing or changed'): frozen.load_binding(sealed)


@pytest.mark.parametrize('value',[[],None,True,{'schema_version':True,'modality':'MRI_T2'}])
def test_malformed_binding_is_rejected_without_traceback(sealed,value,tmp_path,capsys):
    (sealed/'frozen_model.json').write_text(json.dumps(value))
    assert main(['infer','--input',str(tmp_path/'scan.nii.gz'),'--output',str(tmp_path/'out.nii.gz'),
        '--model-bundle',str(sealed),'--modality','MRI_T2'])==2
    assert 'error:' in capsys.readouterr().err
    assert not (tmp_path/'out.nii.gz').exists()


def test_frozen_web_refuses_changes_to_selected_recipe(sealed,tmp_path):
    app=create_fold2_app(model_root=sealed,protocol_manifest=tmp_path/'manifest.csv',output_root=tmp_path/'out',device='cpu',mri_review=True)
    client=TestClient(app)
    assert client.get('/healthz').json()['ready']
    model=client.get('/api/models?modality=MRI_T2').json()['models'][0]
    assert model['frozen_recipe'] and model['strategies']==['single']
    for change in [{'tta':'false'},{'inference_strategy':'ensemble'},{'model':'totalsegmentator'},{'modality':'CT'}]:
        response=client.post('/api/infer',data={'case_id':'SYNTHETIC','modality':'MRI_T2','mode':'general',**change},files={'image':('scan.nii.gz',b'not read: settings must reject first')})
        assert response.status_code==400, response.text
    assert not list((tmp_path/'out').glob('*/prediction.nii.gz'))


def test_frozen_short_command_records_cpu_volume_and_checkpoint(sealed,tmp_path,monkeypatch,capsys):
    progress=tmp_path/'progress.jsonl'
    monkeypatch.setenv('PANSEGAI_PROGRESS_FILE',str(progress))
    scan=tmp_path/'scan.nii.gz'
    image=nib.Nifti1Image(np.arange(60,dtype=np.float32).reshape(3,4,5),np.diag([1,2,3,1]));image.header.set_xyzt_units('mm');nib.save(image,scan)
    (tmp_path/'scan.json').write_text(json.dumps({'schema_version':1,'modality':'MRI_T2','input_sha256':sha(scan)}))
    routes=tmp_path/'routes.json';routes.write_text(json.dumps({'schema_version':1,'routes':{'MRI_T2':{'model_bundle':str(sealed),'protocol_manifest':str(tmp_path/'manifest.csv'),'device':'cpu'}}}))
    def predict(self,image,*,device):
        assert device=='cpu'
        contract,_,_=frozen.load_binding(self.bundle_root)
        return BackendResult(nib.Nifti1Image(np.ones(image.shape,dtype=np.uint8),image.affine,image.header),
            {'checkpoint_sha256':contract['checkpoint_final_sha256'],'requested_device':device},frozenset({0,1}))
    monkeypatch.setattr(frozen.FrozenBackend,'predict',predict)
    assert main([str(scan),'--out',str(tmp_path/'result'),'--config',str(routes)])==0
    assert [(e['stage'],e['status']) for e in map(json.loads,progress.read_text().splitlines())] == [(1,'complete'),(2,'start'),(2,'complete'),(3,'start')]
    record=json.loads((tmp_path/'result/scan_pancreas.json').read_text())
    assert record['resolved_device']=='cpu'
    assert record['model_selection']['folds']==[1]
    assert record['modality_declaration']['source']=='IMAGE_BOUND_USER_DECLARATION'
    assert record['prediction_measurements']['prediction_volume_ml']==pytest.approx(.36)
    text=capsys.readouterr().out
    assert 'Runtime through mask/metadata:' in text and 'Predicted pancreas volume:' in text and 'checkpoint SHA-256:' in text
    data=json.loads(routes.read_text());data['routes']['MRI_T2']['inference_strategy']='ensemble';routes.write_text(json.dumps(data))
    assert main([str(scan),'--out',str(tmp_path/'wrong'),'--config',str(routes)])==2
    assert not (tmp_path/'wrong/scan_pancreas.nii.gz').exists()


@pytest.mark.parametrize('target,expected',[('ct_union',1.),('ct_pancreas',0.)])
def test_saved_case_evaluator_has_explicit_ct_label_definitions(tmp_path,target,expected):
    prediction=tmp_path/'prediction.nii.gz'; reference=tmp_path/'reference.nii.gz'; output=tmp_path/'score.json'
    for path,value in [(prediction,1),(reference,2)]:
        image=nib.Nifti1Image(np.full((3,4,5),value,dtype=np.uint8),np.eye(4));image.header.set_xyzt_units('mm');nib.save(image,path)
    args=['evaluate-case','--prediction',str(prediction),'--reference',str(reference),'--target',target,'--output',str(output)]
    assert main(args)==0
    assert json.loads(output.read_text())['dice']==expected
    original=output.read_bytes();assert main(args)==2;assert output.read_bytes()==original
    output.unlink();nib.save(nib.Nifti1Image(np.full((3,4,5),.5,dtype=np.float32),np.eye(4)),prediction)
    assert main(args)==2 and not output.exists()
