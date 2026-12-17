"""Model integrity and adapter edge cases against synthetic sealed evidence."""
import json
from pathlib import Path
from types import SimpleNamespace
import nibabel as nib
import numpy as np
import pytest

from test_frozen_integration import sealed, sha
from pansegai.inference import frozen


@pytest.mark.parametrize('kind,message', [
    ('status', 'Model recipe is not frozen'),
    ('ambiguous', 'Frozen model identity is ambiguous'),
    ('recipe', 'Unsupported frozen inference recipe'),
    ('profiles', 'Both sealed device runtime profiles are required'),
    ('missing-package', 'one exact sealed CPU or CUDA package profile'),
    ('malformed', 'Malformed frozen model binding or recipe'),
])
def test_frozen_binding_rejects_contract_drift(sealed,monkeypatch,kind,message):
    freeze=sealed/'model_freeze.json';data=json.loads(freeze.read_text());model=data['models'][0]
    if kind=='status':data['status']='DRAFT'
    elif kind=='ambiguous':data['models'].append(model.copy())
    elif kind=='recipe':model['inference']['use_mirroring']=False
    elif kind=='profiles':model['runtime_profiles'].pop('cuda')
    elif kind=='missing-package':
        from importlib.metadata import PackageNotFoundError
        def missing(name):raise PackageNotFoundError(name)
        monkeypatch.setattr(frozen,'version',missing)
    else:model.pop('folds')
    freeze.write_text(json.dumps(data))
    monkeypatch.setitem(frozen.ACCEPTED,'MRI_T2',('test_mri_single',sha(freeze)))
    with pytest.raises(ValueError, match=message):
        frozen.load_binding(sealed,check_runtime=True)


def test_frozen_unknown_seal_and_disabled_tta_reject(sealed):
    (sealed/'model_freeze.json').write_text('{}')
    with pytest.raises(ValueError,match='preselected'):frozen.load_binding(sealed)
    with pytest.raises(ValueError,match='TTA'):frozen.FrozenBackend(sealed,disable_tta=True)._load_contract()


@pytest.mark.parametrize('cancel,failure', [(False,False),(True,False),(False,True)])
def test_frozen_backend_subprocess_and_cancellation_boundaries(sealed,monkeypatch,cancel,failure):
    image=nib.Nifti1Image(np.ones((3,4,5),dtype=np.uint8),np.eye(4));image.header.set_xyzt_units('mm')
    calls=[]
    def execute(argv,**kw):
        work=Path(argv[-2]);calls.append(argv)
        assert argv[-1]=='cpu'
        if failure:return SimpleNamespace(returncode=1,stderr='synthetic worker failure',stdout='')
        nib.save(nib.load(work/'image.nii.gz'),work/'prediction.nii.gz')
        (work/'backend.json').write_text('{"name":"synthetic"}')
        return SimpleNamespace(returncode=0)
    from pansegai.inference.cancellation import RunCancellation
    monkeypatch.setattr(RunCancellation,'run',lambda self,argv,**kw:execute(argv,**kw))
    token=SimpleNamespace(run=execute,check=lambda:None) if cancel else None
    backend=frozen.FrozenBackend(sealed,cancellation=token)
    if failure:
        with pytest.raises(RuntimeError,match='synthetic worker failure'):backend.predict(image,device='cpu')
    else:
        result=backend.predict(image,device='cpu')
        assert result.mask.shape==image.shape and result.provenance['name']=='synthetic'
        assert result.allowed_labels==frozenset({0,1})
    assert len(calls)==1
    with pytest.raises(ValueError,match='CPU or CUDA'):backend.predict(image,device='mps')


@pytest.mark.parametrize('field,value,message', [
    ('model','other','selects the recorded nnU-Net checkpoint'),
    ('backend','other','selects the recorded nnU-Net checkpoint'),
    ('disable_tta',True,'conflicts with the frozen inference recipe'),
    ('fast',True,'conflicts with the frozen inference recipe'),
    ('mri_review',True,'conflicts with the frozen inference recipe'),
    ('mri_release_policy',Path('policy'),'conflicts with the frozen inference recipe'),
    ('inference_strategy','ensemble','frozen inference strategy is single'),
    ('reference',Path('reference'),'requires --overlay-dir'),
])
def test_frozen_cli_rejects_recipe_overrides_before_inference(monkeypatch,field,value,message):
    args=SimpleNamespace(model=None,backend=None,disable_tta=False,fast=False,mri_review=False,
        mri_release_policy=None,inference_strategy='single',_provided_options={'--inference-strategy'},reference=None,
        overlay_dir=None,model_bundle=Path('must-not-load'))
    setattr(args,field,value)
    def forbidden(*args, **kwargs):
        pytest.fail('Invalid options must reject before loading any model or running inference')
    monkeypatch.setattr(frozen, 'load_binding', forbidden)
    from pansegai.inference import runner
    monkeypatch.setattr(runner, 'run_inference', forbidden)
    with pytest.raises(ValueError, match=message):
        frozen.run_frozen_cli(args)
