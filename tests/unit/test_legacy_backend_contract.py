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
    elif kind=='best':
        # Existing file is essential: otherwise this only tests a missing path,
        # not the ban on choosing a best checkpoint instead of the final one.
        (model/'fold_2/checkpoint_best.pth').write_bytes(b'synthetic best')
        kwargs['checkpoint']='checkpoint_best.pth'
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
    messages = {'absent':'must contain fold_2_run_contract', 'json':'Invalid nnU-Net run contract',
        'missing':'missing fields: trainer', 'status':'not a passed frozen-development fold',
        'scope':'not a passed frozen-development fold', 'fold':'fold-2 model bundle only',
        'checkpoint':'Contract checkpoint is missing', 'hash':'checkpoint SHA-256 does not match',
        'best':'Only checkpoint_final.pth is accepted', 'count':'Validation prediction count',
        'case':'not a fold-2 validation case', 'target':'whole-pancreas union'}
    with pytest.raises(ValueError, match=messages[kind]):
        backends.NNUNetV2Backend(root,**kwargs)._load_contract()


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
def test_legacy_prediction_failure_matrix(legacy,tmp_path,monkeypatch,kind):
    root,_,_,model=legacy
    image=nib.Nifti1Image(np.zeros((3,4,5),dtype=np.uint8),np.eye(4))
    monkeypatch.setattr(backends.shutil,'which',lambda n:None if kind=='executable' else 'predict')
    if kind=='executable':
        # Prevent the active venv's real nnUNetv2_predict fallback from making
        # this pass for a later, unrelated missing-mask error.
        monkeypatch.setattr(backends.sys, 'executable', str(tmp_path/'no-console-scripts/python'))
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False),backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda:False))))
    if kind=='model-files':(model/'plans.json').unlink()
    calls=[]
    def run(*a,**kw):
        calls.append(a[0])
        if kind=='worker':raise subprocess.CalledProcessError(1,a[0],stderr='synthetic failure')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(backends.subprocess,'run',run)
    kwargs={'preprocessing_workers':0} if kind=='workers' else {}
    errors = {'device': (ValueError, "Device must be 'cpu', 'cuda' or 'mps'"),
        'workers': (ValueError, 'worker counts must both be at least one'),
        'executable': (RuntimeError, 'nnUNetv2_predict is not available'),
        'cuda': (RuntimeError, 'cannot access a CUDA device'),
        'mps': (RuntimeError, 'cannot access Apple Metal'),
        'model-files': (ValueError, 'must include dataset.json and plans.json'),
        'worker': (RuntimeError, 'nnU-Net prediction failed: synthetic failure'),
        'missing-mask': (RuntimeError, 'without producing the expected NIfTI prediction')}
    error, message = errors[kind]
    with pytest.raises(error, match=message):
        backends.NNUNetV2Backend(root,**kwargs).predict(image,device={'device':'bad','cuda':'cuda','mps':'mps'}.get(kind,'cpu'))
    assert len(calls) == (1 if kind in {'worker', 'missing-mask'} else 0)


@pytest.mark.parametrize('requested,cuda,mps,allow,expected', [('auto',True,False,False,'cuda'),('auto',False,True,True,'mps'),('auto',False,False,False,'cpu'),('mps',False,True,True,'mps')])
def test_device_resolution_without_real_gpu(monkeypatch,requested,cuda,mps,allow,expected):
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:cuda),backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda:mps))))
    assert backends.choose_device(requested,allow_mps=allow)==expected


def test_invalid_devices_and_missing_torch_fail(monkeypatch):
    with pytest.raises(ValueError, match="Device must be 'auto', 'cpu', 'cuda' or 'mps'"):
        backends.choose_device('bad',allow_mps=False)
    with pytest.raises(ValueError, match='task must be total'):
        backends.TotalSegmentatorBackend(task='bad').predict(None,device='cpu')
    monkeypatch.setitem(sys.modules,'torch',None)
    with pytest.raises(RuntimeError,match='PyTorch'):backends.choose_device('auto',allow_mps=False)
