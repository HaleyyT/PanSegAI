"""Configured commands: real volume IO and guards, stubbed model execution."""
import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

import pansegai.cli.main as cli
from pansegai.inference.backends import BackendResult, NNUNetV2Backend, _sha256_file
from test_mri_review import bundle
from test_mri_release import release


def declaration(image, modality='CT'):
    path=image.with_name(image.name.removesuffix('.gz').removesuffix('.nii')+'.json')
    path.write_text(json.dumps({'schema_version':1,'modality':modality,'input_sha256':_sha256_file(image)}))
    return path


@pytest.fixture
def routed_ct(tmp_path, monkeypatch):
    monkeypatch.delenv('PANSEGAI_ROUTES_CONFIG', raising=False)
    image=tmp_path/'scan.nii.gz'
    nib.save(nib.Nifti1Image(np.arange(120,dtype=np.int16).reshape(4,5,6),np.diag([.8,.9,2,1])),image)
    manifest=tmp_path/'manifest.csv'
    manifest.write_text('case_id,role,cv_fold,image_sha256\nknown,development,2,'+_sha256_file(image)+'\n')
    model=tmp_path/'model';model.mkdir()
    contract={'fold':2,'target_mapping':{'0':0,'1':1,'2':1},'checkpoint_final_sha256':'a'*64,
              'frozen_manifest_sha256':_sha256_file(manifest)}
    monkeypatch.setattr(NNUNetV2Backend,'_load_contract',lambda self:(contract,model,model/'checkpoint_final.pth'))
    calls=[]
    def predict(self,image,*,device):
        calls.append((self.bundle_root,self.demo_case_id,self.disable_tta,device))
        return BackendResult(nib.Nifti1Image((np.asarray(image.dataobj)>60).astype(np.uint8),image.affine),{'name':'nnunetv2'})
    monkeypatch.setattr(NNUNetV2Backend,'predict',predict)
    monkeypatch.setattr(cli,'choose_device',lambda request,**kwargs:request)
    config=tmp_path/'routes.json'
    config.write_text(json.dumps({'schema_version':1,'default_modality':'CT','routes':{'CT':{
        'model_bundle':'model','protocol_manifest':'manifest.csv','device':'cpu','disable_tta':True}}}))
    metadata=declaration(image)
    return SimpleNamespace(image=image,metadata=metadata,manifest=manifest,model=model,
                           config=config,contract=contract,calls=calls)


def test_short_command_uses_bound_model_and_records_identity(routed_ct,tmp_path,monkeypatch,capsys):
    r=routed_ct;monkeypatch.setenv('PANSEGAI_ROUTES_CONFIG',str(r.config))
    folder=tmp_path/'result'
    assert cli.main([str(r.image),'--out',str(folder)])==0
    assert r.calls==[(r.model,None,True,'cpu')]
    metadata=json.loads((folder/'scan_pancreas.json').read_text())
    assert metadata['routing']['config_sha256']==_sha256_file(r.config)
    assert metadata['modality_declaration']['sha256']==_sha256_file(r.metadata)
    assert metadata['modality_declaration']['sequence_authenticity_verified'] is False
    assert metadata['upload_context']['training_exposure']=='HELD_OUT_BY_FOLD_2'
    assert metadata['model_selection']['checkpoint_sha256']=='a'*64
    mask=nib.load(folder/'scan_pancreas.nii.gz');image=nib.load(r.image)
    assert mask.shape==image.shape and np.array_equal(mask.affine,image.affine)
    output=capsys.readouterr().out
    assert 'Modality: CT' in output and 'Runtime through mask/metadata:' in output
    assert 'Checkpoint SHA-256: '+'a'*64 in output


@pytest.mark.parametrize('problem',['missing','wrong_hash','unsupported','conflict','oversized','duplicate'])
def test_uncertain_or_conflicting_metadata_rejects_before_model(routed_ct,tmp_path,capsys,problem):
    r=routed_ct;options=[]
    if problem=='missing':r.metadata.unlink()
    else:
        d=json.loads(r.metadata.read_text())
        if problem=='wrong_hash':d['input_sha256']='b'*64
        if problem=='unsupported':d['modality']='MRI_T1'
        if problem=='conflict':options=['--modality','MRI_T2','--input-metadata',str(r.metadata)]
        if problem=='oversized':d['extra']='x'*17000
        r.metadata.write_text(json.dumps(d))
        if problem=='duplicate':
            r.metadata.write_text(r.metadata.read_text().replace('"modality": "CT"', '"modality": "MRI_T2", "modality": "CT"'))
    assert cli.main([str(r.image),'--out',str(tmp_path/'result'),'--config',str(r.config),*options])==2
    assert not r.calls and not (tmp_path/'result').exists()
    assert 'error:' in capsys.readouterr().err


def test_input_changed_after_routing_rejects_before_model(routed_ct,tmp_path,monkeypatch):
    original=cli.run_inference
    def mutate_then_run(input_path,*args,**kwargs):
        image=nib.load(input_path)
        nib.save(nib.Nifti1Image(np.asarray(image.dataobj).copy()+1,image.affine),input_path)
        return original(input_path,*args,**kwargs)
    monkeypatch.setattr(cli,'run_inference',mutate_then_run)
    out=tmp_path/'result'
    assert cli.main([str(routed_ct.image),'--out',str(out),'--config',str(routed_ct.config)])==2
    assert not routed_ct.calls and not list(out.glob('*_pancreas.nii.gz'))


def test_explicit_declaration_is_labelled_and_does_not_guess(routed_ct,tmp_path):
    r=routed_ct;r.metadata.unlink();out=tmp_path/'result'
    assert cli.main([str(r.image),'--out',str(out),'--config',str(r.config),'--modality','CT'])==0
    d=json.loads((out/'scan_pancreas.json').read_text())
    assert d['modality_declaration']['source']=='EXPLICIT_CLI_DECLARATION'


@pytest.mark.parametrize('option',['--model-bundle','--enable-tta'])
def test_conflicting_release_settings_reject(routed_ct,tmp_path,option):
    r=routed_ct
    extra=['--model-bundle',str(tmp_path/'other')] if option=='--model-bundle' else ['--enable-tta']
    assert cli.main([str(r.image),'--out',str(tmp_path/'out'),'--config',str(r.config),*extra])==2
    assert not r.calls


def test_locked_case_guard_remains_active(routed_ct,tmp_path):
    r=routed_ct;r.manifest.write_text(r.manifest.read_text().replace('development','internal_test'))
    r.contract['frozen_manifest_sha256']=_sha256_file(r.manifest)
    assert cli.main([str(r.image),'--out',str(tmp_path/'out'),'--config',str(r.config)])==2
    assert not r.calls


def test_no_modality_fallback(routed_ct,tmp_path):
    r=routed_ct;declaration(r.image,'MRI_T2')
    assert cli.main([str(r.image),'--out',str(tmp_path/'out'),'--config',str(r.config)])==2
    assert not r.calls


def test_short_mri_command_uses_verified_policy_and_same_tta(release,tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(cli,'choose_device',lambda requested,**kwargs:requested)
    config=tmp_path/'routes.json'
    config.write_text(json.dumps({'schema_version':1,'routes':{'MRI_T2':{
        'model_bundle':str(release.fold0),'protocol_manifest':str(release.bundle.manifest),
        'mri_release_policy':str(release.policy),'device':'cpu','disable_tta':True}}}))
    declaration(release.bundle.image,'MRI_T2');folder=tmp_path/'results'
    assert cli.main([str(release.bundle.image),'--out',str(folder),'--config',str(config)])==0
    assert release.calls==[('single',True,'cpu')]
    output=next(folder.glob('*_pancreas.json'));d=json.loads(output.read_text())
    assert d['modality']=='MRI_T2' and d['routing']['disable_tta'] is True
    assert d['modality_declaration']['source']=='IMAGE_BOUND_USER_DECLARATION'
    assert 'Modality: MRI_T2' in capsys.readouterr().out
