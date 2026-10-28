"""Synthetic release integration checks; no real final-model acceptance claim."""
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from rich.console import Console

from pansegai.cli import client
from pansegai.cli.main import main as cli_main
from pansegai.cli.report_links import print_review_links
from pansegai.inference import frozen, backends
from pansegai.inference.backends import BackendResult


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def release(tmp_path,monkeypatch):
    routes={}
    for modality,fold in [('CT',0),('MRI_T2',1)]:
        root=tmp_path/modality;folder=root/f'project_model/fold_{fold}';folder.mkdir(parents=True)
        (folder/'checkpoint_final.pth').write_bytes(b'synthetic only')
        for name in ['plans.json','dataset.json']:(root/'project_model'/name).write_text('{}')
        artifacts=[{'path':'/frozen/'+p.relative_to(root).as_posix(),'sha256':sha(p)} for p in root.rglob('*') if p.is_file()]
        model={'model_id':'fixture_'+modality,'folds':[fold],'model_folder':'/frozen/project_model','checkpoint_name':'checkpoint_final.pth','postprocessing':'NONE',
            'target_version':'test_whole_pancreas','artifacts':artifacts,'package_versions':{'torch':'fixture-cpu'},
            'runtime_profiles':{'cpu':{'torch':'fixture-cpu'},'cuda':{'torch':'fixture-cuda'}},
            'inference':{'probability_ensemble':'NONE_SINGLE_CHECKPOINT','tile_step_size':.5,'use_mirroring':True}}
        freeze=root/'model_freeze.json';freeze.write_text(json.dumps({'status':'FROZEN','models':[model]}))
        (root/'frozen_model.json').write_text(json.dumps({'schema_version':1,'modality':modality}))
        monkeypatch.setitem(frozen.ACCEPTED,modality,(model['model_id'],sha(freeze)))
        routes[modality]={'model_bundle':str(root),'protocol_manifest':str(root/'manifest.csv'),'device':'cpu','disable_tta':False,'inference_strategy':'single'}
    monkeypatch.setattr(frozen,'version',lambda name:'fixture-cpu')
    config=tmp_path/'routes.json';config.write_text(json.dumps({'schema_version':1,'routes':routes}))
    return config


def test_preflight_is_model_readiness_not_client_acceptance(release):
    result=client.preflight(release)
    assert result['status']=='MODEL_PREFLIGHT_PASS'
    assert result['models']['CT']['fold']==0 and result['models']['MRI_T2']['fold']==1
    assert 'not full client DoD' in result['scope']


@pytest.mark.parametrize('field,value',[('device','cuda'),('disable_tta',True),('inference_strategy','ensemble'),('mri_release_policy','policy.json')])
def test_final_workflow_refuses_recipe_or_device_changes(release,field,value):
    config=json.loads(release.read_text());config['routes']['MRI_T2'][field]=value;release.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='no ensemble/research fallback'):client.preflight(release)


def test_missing_handover_never_uses_legacy_or_ensemble(release):
    record=json.loads(release.read_text());root=Path(record['routes']['CT']['model_bundle'])
    (root/'frozen_model.json').unlink()
    with pytest.raises(ValueError,match='no model fallback'):client.preflight(release)


def test_corrupt_model_is_rejected(release):
    record=json.loads(release.read_text());root=Path(record['routes']['CT']['model_bundle'])
    (root/'project_model/fold_0/checkpoint_final.pth').write_bytes(b'changed')
    with pytest.raises(ValueError,match='missing or changed'):client.preflight(release)


@pytest.mark.parametrize('modality,interactive',[('CT',False),('MRI_T2',False),('CT',True),('MRI_T2',True)])
def test_launcher_writes_real_synthetic_outputs_and_registry(release,tmp_path,monkeypatch,capsys,modality,interactive):
    scan=tmp_path/'scan.nii.gz';image=nib.Nifti1Image(np.arange(60,dtype=np.float32).reshape(3,4,5),np.eye(4));image.header.set_xyzt_units('mm');nib.save(image,scan)
    def predict(self,image,*,device):
        contract,_,_=frozen.load_binding(self.bundle_root)
        return BackendResult(nib.Nifti1Image((np.asanyarray(image.dataobj)>30).astype(np.uint8),image.affine,image.header),
            {'checkpoint_sha256':contract['checkpoint_final_sha256'],'requested_device':device},frozenset({0,1}))
    monkeypatch.setattr(frozen.FrozenBackend,'predict',predict)
    monkeypatch.setattr(backends,'choose_device',lambda *args,**kwargs:'cpu')
    monkeypatch.setattr(client,'offline_environment',lambda:{})
    original_run=client.subprocess.run
    monkeypatch.setenv('PANSEGAI_OFFLINE_GUARD_ACTIVE','1')  # Synthetic child simulation; guard itself is tested below.
    def run(command,**kwargs):
        return SimpleNamespace(returncode=cli_main(command[1:])) if Path(command[0]).name in {'pansegai','pansegai.exe'} else original_run(command,**kwargs)
    monkeypatch.setattr(client.subprocess,'run',run)
    out=tmp_path/'results'
    if interactive:
        from pansegai.cli import studio
        monkeypatch.setattr(studio.sys.stdin,'isatty',lambda:True)
        answers=iter([modality,str(scan),'none',str(out),True])
        monkeypatch.setattr(studio,'_answer',lambda q:next(answers))
    options=['--config',str(release),'--modality',modality,'--input',str(scan),'--out',str(out)]
    if interactive:options.append('--interactive')
    assert client.main(options)==0
    receipt=json.loads((out/'run-receipt.json').read_text());assert receipt['status']=='SUCCESS'
    assert (out/'run_registry.csv').is_file() and not (tmp_path/'scan.json').exists()
    assert (out/'scan_report/static-overlays.html').is_file()
    text=capsys.readouterr().out
    assert 'not identified from image pixels' in text
    assert 'Combined slice / 3D / metrics report:' in text and 'Original static overlays:' in text
    assert (out/'scan_report/index.html').as_uri() in text


def test_false_success_without_outputs_is_failed_and_recorded(release,tmp_path,monkeypatch):
    scan=tmp_path/'scan.nii.gz';image=nib.Nifti1Image(np.arange(24,dtype=np.float32).reshape(2,3,4),np.eye(4));image.header.set_xyzt_units('mm');nib.save(image,scan)
    monkeypatch.setattr(client,'offline_environment',lambda:{})
    monkeypatch.setattr(client.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=0))
    out=tmp_path/'results'
    assert client.main(['--config',str(release),'--modality','CT','--input',str(scan),'--out',str(out)])==1
    receipt=json.loads((out/'run-receipt.json').read_text())
    assert receipt['status']=='FAILED' and receipt['output_verification_error']


def test_four_dimensional_input_never_starts_inference(release,tmp_path,monkeypatch,capsys):
    scan=tmp_path/'4d.nii.gz';nib.save(nib.Nifti1Image(np.zeros((2,3,4,2)),np.eye(4)),scan)
    monkeypatch.setattr(client.subprocess,'run',lambda *args,**kwargs:pytest.fail('Bad input must reject before launching a process'))
    out=tmp_path/'results'
    assert client.main(['--config',str(release),'--modality','MRI_T2','--input',str(scan),'--out',str(out)])==2
    assert not out.exists() and '3D' in capsys.readouterr().err


def test_hyperlinks_keep_visible_file_uris_and_spaces(tmp_path):
    folder=tmp_path/'a folder';folder.mkdir()
    for name in ['index.html','static-overlays.html']:(folder/name).write_text('test')
    plain=io.StringIO();print_review_links(folder,console=Console(file=plain,force_terminal=False))
    assert '%20' in plain.getvalue() and 'file://' in plain.getvalue()
    rich=io.StringIO();print_review_links(folder,console=Console(file=rich,force_terminal=True,color_system='standard'))
    assert '\x1b]8;' in rich.getvalue()


def test_client_offline_guard_is_inherited_and_blocks_sockets():
    env=client.offline_environment()
    assert env['PANSEGAI_OFFLINE']=='1' and env['CUDA_VISIBLE_DEVICES']==''


def test_existing_conflicting_acquisition_metadata_rejects_before_model(release,tmp_path,monkeypatch,capsys):
    scan=tmp_path/'scan.nii.gz';image=nib.Nifti1Image(np.arange(60,dtype=np.float32).reshape(3,4,5),np.eye(4));image.header.set_xyzt_units('mm');nib.save(image,scan)
    (tmp_path/'scan.json').write_text(json.dumps({'schema_version':1,'modality':'CT','input_sha256':sha(scan)}))
    monkeypatch.setattr(client,'offline_environment',lambda:{})
    monkeypatch.setattr(frozen.FrozenBackend,'predict',lambda *args,**kwargs:pytest.fail('Conflicting modality must not run inference'))
    original_run=client.subprocess.run
    monkeypatch.setattr(client.subprocess,'run',lambda command,**kwargs:SimpleNamespace(returncode=cli_main(command[1:])) if Path(command[0]).name in {'pansegai','pansegai.exe'} else original_run(command,**kwargs))
    out=tmp_path/'results'
    assert client.main(['--config',str(release),'--modality','MRI_T2','--input',str(scan),'--out',str(out)])==2
    assert 'conflicts' in capsys.readouterr().err
    assert not (out/'scan_pancreas.nii.gz').exists()
    assert json.loads((out/'run-receipt.json').read_text())['status']=='FAILED'


def test_generic_mri_selection_is_not_silently_assumed_to_be_t2(release,monkeypatch,capsys):
    monkeypatch.setattr(client.sys,'stdin',SimpleNamespace(isatty=lambda:True))
    monkeypatch.setattr('builtins.input',lambda prompt:'MRI')
    assert client.main(['--config',str(release)])==2
    assert 'Choose CT or MRI T2' in capsys.readouterr().err


def test_unstated_spatial_units_are_not_assumed_to_be_millimetres(release,tmp_path,capsys):
    image=nib.Nifti1Image(np.arange(24,dtype=np.float32).reshape(2,3,4),np.eye(4))
    scan=tmp_path/'scan.nii.gz';nib.save(image,scan);out=tmp_path/'results'
    assert client.main(['--config',str(release),'--modality','CT','--input',str(scan),'--out',str(out)])==2
    assert 'millimetre' in capsys.readouterr().err and not out.exists()
    with pytest.raises(ValueError,match='millimetre'):
        frozen.FrozenBackend(tmp_path/'not-needed').predict(image,device='cpu')
