"""Synthetic checks for sealed comparator routing; never runs a neural model."""
import hashlib
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest
from pansegai.cli.main import main
from pansegai.inference import pretrained
from pansegai.inference.backends import BackendResult

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@pytest.fixture
def package(tmp_path,monkeypatch):
    root=tmp_path/'pretrained'; files={}
    for task in [291,850]:
        asset=root/f'weights/Dataset{task:03d}_synthetic/fold_0/checkpoint_final.pth'
        asset.parent.mkdir(parents=True);asset.write_bytes(b'SYNTHETIC_NOT_A_MODEL')
        files[asset.relative_to(root/'weights').as_posix()]=sha(asset)
    binding={'schema_version':1,'task_ids':{'CT':[291,292,293,294,295],'MRI_T2':[850,851]},'files':files,'tasks':{'CT':'total','MRI_T2':'total_mr'},'new_CPU_package_profile':{'torch':'TEST_CPU'}}
    path=root/'pretrained_model.json';path.write_text(json.dumps(binding));monkeypatch.setattr(pretrained,'ACCEPTED',sha(path));monkeypatch.setattr(pretrained,'version',lambda n:'2.18.0' if n=='TotalSegmentator' else 'TEST_CPU');return root

def test_exact_pretrained_binding_assets_and_runtime(package,monkeypatch):
    assert pretrained.load_binding(package,'CT')[0]['task_ids']['CT']==[291,292,293,294,295]
    monkeypatch.setattr(pretrained,'version',lambda n:'WRONG')
    with pytest.raises(ValueError,match='package profile'):pretrained.load_binding(package,'MRI_T2')

@pytest.mark.parametrize('change',['missing','corrupt','binding'])
def test_pretrained_tampering_refused(package,change):
    asset=next((package/'weights').rglob('*.pth'))
    if change=='missing':asset.unlink()
    elif change=='corrupt':asset.write_bytes(b'CHANGED')
    else:(package/'pretrained_model.json').write_text('{}')
    with pytest.raises(ValueError,match='changed|missing'):pretrained.load_binding(package,'CT')

@pytest.mark.parametrize('modality',['CT','MRI_T2'])
@pytest.mark.parametrize('foreground',[False,True])
def test_short_command_routes_pretrained_without_project_ensemble(package,tmp_path,monkeypatch,modality,foreground):
    scan=tmp_path/'scan.nii.gz';image=nib.Nifti1Image(np.arange(60,dtype=np.float32).reshape(3,4,5),np.eye(4));image.header.set_xyzt_units('mm');nib.save(image,scan);(tmp_path/'scan.json').write_text(json.dumps({'schema_version':1,'modality':modality,'input_sha256':sha(scan)}));config=tmp_path/'comparators.json';config.write_text(json.dumps({'schema_version':1,'routes':{modality:{'model_bundle':str(package),'protocol_manifest':str(tmp_path/'manifest.csv'),'device':'cpu','disable_tta':False,'inference_strategy':'single'}}}))
    calls=[]
    def predict(self,image,*,device):
        assert device=='cpu';calls.append(self.modality);return BackendResult(nib.Nifti1Image(np.full(image.shape,int(foreground),dtype=np.uint8),image.affine,image.header),{'name':'SYNTHETIC','checkpoint_hashes':{'synthetic':'0'*64}},frozenset({0,1}))
    monkeypatch.setattr(pretrained.PackagedTotalSegmentatorBackend,'predict',predict)
    assert main([str(scan),'--out',str(tmp_path/'out'),'--config',str(config)])==0
    metadata=json.loads((tmp_path/'out/scan_pancreas.json').read_text());assert metadata['modality']==modality and metadata['resolved_device']=='cpu' and metadata['model_selection']['task']==('total' if modality=='CT' else 'total_mr') and calls==[modality]
    assert (tmp_path/'out/scan_report/index.html').is_file()
    assert metadata['prediction_measurements']['predicted_foreground_voxels']==(60 if foreground else 0)
    for flags in [['--fast'],['--device','cuda'],['--model','nnunet']]:
        assert main([str(scan),'--out',str(tmp_path/('bad'+str(len(flags))+flags[-1])),'--config',str(config),*flags])==2
    assert calls==[modality]
