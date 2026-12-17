from pathlib import Path
from types import SimpleNamespace
import json
import copy

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from test_mri_review import bundle, sha
from pansegai.inference.mri_release import MRIReleaseBackend, load_release_policy
from pansegai.inference.backends import BackendResult
from pansegai.web.app import create_fold2_app
from pansegai.cli.main import main


@pytest.fixture
def release(bundle, tmp_path, monkeypatch):
    root=tmp_path/'release'; root.mkdir()
    snapshot_path=Path(bundle.contract['snapshot_path'])
    snapshot=json.loads(snapshot_path.read_text());snapshot['folds']=[]
    contracts=[]
    for fold in range(3):
        c=copy.deepcopy(bundle.contract);c['fold']=fold;c['planned_training_epochs']=100
        checkpoint=Path(bundle.contract['checkpoint_path']).parent.parent/f'fold_{fold}'/'checkpoint_final.pth'
        checkpoint.parent.mkdir(exist_ok=True);checkpoint.write_bytes(f'weights_{fold}'.encode())
        c['checkpoint_path']=str(checkpoint);c['checkpoint_final_sha256']=sha(checkpoint)
        c['protocol_manifest_path']=str(bundle.manifest)
        if fold: c['review_cases']={}
        snapshot['folds'].append({'fold':fold,'checkpoint_sha256':sha(checkpoint)})
        contracts.append(c)
    snapshot_path.write_text(json.dumps(snapshot))
    for c in contracts:
        c['snapshot_sha256']=sha(snapshot_path)
        target=root/f"fold_{c['fold']}";target.mkdir()
        (target/'mri_review_contract.json').write_text(json.dumps(c))
    policy={'scope':'MRI_T2_RESEARCH_DEPLOYMENT','authority':'USER_DELEGATED_20261013',
        'general_uploads':True,'default_strategy':'single','single_fold':0,
        'ensemble_rule':'equal_weight_native_grid_probability_mean','target_mapping':{'0':0,'1':1},
        'checkpoint_sha256':{str(c['fold']):c['checkpoint_final_sha256'] for c in contracts},
        'snapshot_sha256':sha(snapshot_path)}
    policy_path=root/'mri_release_policy.json';policy_path.write_text(json.dumps(policy))
    calls=[]
    def predict(self,image,*,device):
        calls.append((self.strategy,self.disable_tta,device))
        return BackendResult(nib.Nifti1Image((np.asanyarray(image.dataobj)>3000).astype(np.uint8),image.affine),
            {'name':'nnunetv2','modality':'MRI_T2','fold':0 if self.strategy=='single' else None,
             'checkpoint_sha256':contracts[0]['checkpoint_final_sha256'] if self.strategy=='single' else None,
             'test_time_augmentation_enabled':not self.disable_tta,'inference_strategy':self.strategy})
    monkeypatch.setattr(MRIReleaseBackend,'predict',predict)
    return SimpleNamespace(root=root,fold0=root/'fold_0',policy=policy_path,bundle=bundle,calls=calls)


def client(release,tmp_path):
    return TestClient(create_fold2_app(model_root=release.fold0,protocol_manifest=release.bundle.manifest,
        output_root=tmp_path/'out',mri_review=True,mri_release_policy=release.policy,device='cpu',disable_tta=True))


def test_release_catalog_and_default(release,tmp_path):
    api=client(release,tmp_path)
    assert api.get('/healthz').json()['mri_research_release']
    records=api.get('/api/models?modality=MRI_T2').json()['models']
    baseline=next(r for r in records if r['id']=='nnunet')
    assert baseline['available'] and not baseline['review_only']
    assert baseline['strategies']==['single','ensemble']
    assert not next(r for r in records if r['id']=='pansegai')['available']


@pytest.mark.parametrize('strategy',['single','ensemble'])
def test_general_upload_measurements_and_provenance(release,tmp_path,strategy):
    api=client(release,tmp_path)
    response=api.post('/api/infer',data={'case_id':'NEW_SCAN','modality':'MRI_T2','model':'nnunet',
        'mode':'general','device':'cpu','inference_strategy':strategy},files={'image':('renamed.nii.gz',release.bundle.image.read_bytes())})
    assert response.status_code==200,response.text
    data=response.json();assert data['metrics']['prediction_volume_ml']>0
    assert 'dice' not in data['metrics']
    assert not data['upload_context']['development_review_only']
    selection=data['provenance']['model_selection']
    assert selection['inference_strategy']==strategy
    if strategy=='ensemble':
        assert selection['fold'] is None and selection['checkpoint_sha256'] is None
        assert selection['folds']==[0,1,2]
        assert data['upload_context']['training_exposure']=='TWO_MEMBERS_TRAINED_ON_CASE'


def test_ensemble_cannot_be_reported_as_held_out_review(release,tmp_path):
    response=client(release,tmp_path).post('/api/infer',data={'case_id':'CASE','modality':'MRI_T2','model':'nnunet',
        'mode':'verified','inference_strategy':'ensemble'},files={'image':('scan.nii.gz',release.bundle.image.read_bytes())})
    assert response.status_code==400
    assert not release.calls


def test_policy_cannot_change_model_weights(release):
    p=json.loads(release.policy.read_text());p['checkpoint_sha256']['2']='wrong';release.policy.write_text(json.dumps(p))
    with pytest.raises(ValueError):load_release_policy(release.policy,release.fold0)


def test_cli_general_mri_uses_tested_tta_off_default(release,tmp_path):
    output=tmp_path/'mask.nii.gz'
    assert main(['infer','--model','nnunet','--modality','MRI_T2','--input',str(release.bundle.image),
        '--output',str(output),'--model-bundle',str(release.fold0),
        '--mri-release-policy',str(release.policy),'--device','cpu'])==0
    assert release.calls==[('single',True,'cpu')]
    metadata=json.loads(output.with_suffix('').with_suffix('.json').read_text())
    assert metadata['model_selection']['fold']==0
    assert 'prediction_measurements' in metadata


def test_cli_and_web_catalogs_show_the_same_verified_checkpoint(release,tmp_path,capsys,monkeypatch):
    arguments=['models','--modality','MRI_T2','--model-bundle',str(release.fold0),
               '--mri-release-policy',str(release.policy)]
    assert main([*arguments,'--json'])==0
    records=json.loads(capsys.readouterr().out)['models']
    baseline=next(record for record in records if record['id']=='nnunet')
    web_baseline=next(record for record in client(release,tmp_path).get('/api/models?modality=MRI_T2').json()['models']
                      if record['id']=='nnunet')
    assert baseline['binding']==web_baseline['binding']
    assert baseline['binding']['checkpoint_final_sha256']==json.loads(release.policy.read_text())['checkpoint_sha256']['0']
    monkeypatch.setenv('COLUMNS','240')
    assert main(arguments)==0
    display=capsys.readouterr().out
    assert 'Fold: 0; epochs: 100' in display
    assert baseline['binding']['trainer'] in display
    assert baseline['binding']['checkpoint_final_sha256'] in display


def test_cli_catalog_does_not_advertise_a_changed_checkpoint(release,capsys):
    policy=json.loads(release.policy.read_text());policy['checkpoint_sha256']['0']='wrong'
    release.policy.write_text(json.dumps(policy))
    assert main(['models','--modality','MRI_T2','--model-bundle',str(release.fold0),
                 '--mri-release-policy',str(release.policy),'--json'])==0
    records=json.loads(capsys.readouterr().out)['models']
    assert not any(record['available'] for record in records)
    assert all('binding' not in record for record in records)
