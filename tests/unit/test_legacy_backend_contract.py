"""Keep legacy adapters fail-closed while the client uses the newer sealed route."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import nibabel as nib
import numpy as np
import pytest
from pansegai.inference import backends


@pytest.fixture
def legacy(tmp_path):
    root=tmp_path/'bundle';model=root/'Dataset/model';fold=model/'fold_2';fold.mkdir(parents=True)
    checkpoint=fold/'checkpoint_final.pth';checkpoint.write_bytes(b'synthetic')
    (model/'plans.json').write_text('{}');(model/'dataset.json').write_text('{}')
    validation=fold/'validation';validation.mkdir();(validation/'CASE.nii.gz').touch()
    contract={'status':'PASS','run_scope':'FROZEN_DEVELOPMENT_OOF_FOLD','fold':2,
        'target_mapping':{'0':0,'1':1,'2':1},'dataset_id':1,'trainer':'synthetic',
        'configuration':'3d_fullres','plans_identifier':'plans','checkpoint_relative_path':str(checkpoint.relative_to(root)),
        'checkpoint_final_sha256':backends._sha256_file(checkpoint),
        'validation_relative_path':str(validation.relative_to(root)),'validation_prediction_count':1}
    path=root/'fold_2_run_contract.json';path.write_text(json.dumps(contract))
    return root,contract,path,model


@pytest.mark.parametrize('kind', ['absent','json','missing','status','scope','fold','checkpoint','hash','best','count','case','target'])
def test_legacy_contract_invalid_matrix(legacy,kind):
    root,contract,path,model=legacy;kwargs={}
    if kind=='absent':path.unlink()
    elif kind=='json':path.write_text('{')
    elif kind=='best':kwargs['checkpoint']='checkpoint_best.pth'
    elif kind=='case':kwargs['demo_case_id']='not-held-out'
    else:
        if kind=='missing':contract.pop('trainer')
        elif kind=='status':contract['status']='FAIL'
        elif kind=='scope':contract['run_scope']='UNKNOWN'
        elif kind=='fold':contract['fold']=1
        elif kind=='checkpoint':contract['checkpoint_relative_path']='missing.pth'
        elif kind=='hash':contract['checkpoint_final_sha256']='changed'
        elif kind=='count':contract['validation_prediction_count']=2
        elif kind=='target':contract['target_mapping']={'0':0,'1':1,'2':0}
        path.write_text(json.dumps(contract))
    with pytest.raises(ValueError):backends.NNUNetV2Backend(root,**kwargs)._load_contract()


@pytest.mark.parametrize('device,workers,disable_tta', [('cpu',1,False),('cpu',2,True),('cuda',1,False),('mps',1,False)])
def test_legacy_prediction_command_and_result(legacy,monkeypatch,device,workers,disable_tta):
    root,contract,path,model=legacy
    image=nib.Nifti1Image(np.zeros((3,4,5),dtype=np.uint8),np.eye(4));calls=[]
    monkeypatch.setattr(backends.shutil,'which',lambda n:'nnUNetv2_predict')
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True),backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda:True))))
    def run(argv,**kwargs):
        calls.append((argv,kwargs));out=Path(argv[argv.index('-o')+1])
        nib.save(image,out/'pansegai_demo.nii.gz')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(backends.subprocess,'run',run)
    result=backends.NNUNetV2Backend(root,preprocessing_workers=workers,disable_tta=disable_tta).predict(image,device=device)
    assert result.mask.shape==image.shape and result.allowed_labels==frozenset({0,1})
    assert result.provenance['test_time_augmentation_enabled']==(not disable_tta)
    assert result.provenance['io_execution']==('upstream_sequential' if device=='cpu' and workers==1 else 'upstream_multiprocessing')
    assert ('--disable_tta' in calls[0][0])==disable_tta
    if device=='mps':assert calls[0][1]['env']['PYTORCH_ENABLE_MPS_FALLBACK']=='1'


@pytest.mark.parametrize('kind', ['device','workers','executable','cuda','mps','model-files','worker','missing-mask'])
def test_legacy_prediction_failure_matrix(legacy,monkeypatch,kind):
    root,_,_,model=legacy
    image=nib.Nifti1Image(np.zeros((3,4,5),dtype=np.uint8),np.eye(4))
    monkeypatch.setattr(backends.shutil,'which',lambda n:None if kind=='executable' else 'predict')
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False),backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda:False))))
    if kind=='model-files':(model/'plans.json').unlink()
    def run(*a,**kw):
        if kind=='worker':raise subprocess.CalledProcessError(1,a[0],stderr='synthetic failure')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(backends.subprocess,'run',run)
    kwargs={'preprocessing_workers':0} if kind=='workers' else {}
    with pytest.raises((ValueError,RuntimeError)):
        backends.NNUNetV2Backend(root,**kwargs).predict(image,device={'device':'bad','cuda':'cuda','mps':'mps'}.get(kind,'cpu'))


@pytest.mark.parametrize('requested,cuda,mps,allow,expected', [('auto',True,False,False,'cuda'),('auto',False,True,True,'mps'),('auto',False,False,False,'cpu'),('mps',False,True,True,'mps')])
def test_device_resolution_without_real_gpu(monkeypatch,requested,cuda,mps,allow,expected):
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:cuda),backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda:mps))))
    assert backends.choose_device(requested,allow_mps=allow)==expected


def test_invalid_devices_and_missing_torch_fail(monkeypatch):
    with pytest.raises(ValueError):backends.choose_device('bad',allow_mps=False)
    with pytest.raises(ValueError):backends.TotalSegmentatorBackend(task='bad').predict(None,device='cpu')
    monkeypatch.setitem(sys.modules,'torch',None)
    with pytest.raises(RuntimeError,match='PyTorch'):backends.choose_device('auto',allow_mps=False)
