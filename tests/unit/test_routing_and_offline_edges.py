"""Offline IPC boundary and explicit route validation with no model execution."""
import json
from pathlib import Path
import runpy
import socket
import sys
from types import SimpleNamespace
import nibabel as nib
import numpy as np
import pytest
from pansegai.cli.main import build_parser
from pansegai.inference import cli_routing as routing, pretrained
from test_packaged_pretrained import package


@pytest.mark.parametrize('enabled',[False,True])
def test_offline_audit_hook_does_not_enable_network(monkeypatch,enabled):
    import pansegai.runtime_offline as offline
    hooks=[];monkeypatch.setattr(sys,'addaudithook',hooks.append)
    monkeypatch.setenv('PANSEGAI_OFFLINE','1' if enabled else '0')
    runpy.run_path(str(Path(offline.__file__).parent/'sitecustomize.py'))
    assert len(hooks)==int(enabled)
    if enabled:
        for event,args in [('socket.getaddrinfo',()),('socket.gethostbyname',()),('socket.connect',(SimpleNamespace(family=socket.AF_INET),)),('socket.sendto',(SimpleNamespace(family=socket.AF_INET6),))]:
            with pytest.raises(PermissionError,match='network access'):hooks[0](event,args)
        hooks[0]('open',())
        if hasattr(socket,'AF_UNIX'):hooks[0]('socket.connect',(SimpleNamespace(family=socket.AF_UNIX),))


@pytest.mark.parametrize('change', ['object','schema','default','profile','mri-policy','device','workers','tta','missing-route','strategy','explicit-strategy','empty-path','explicit-path','tta-conflict'])
def test_configured_route_invalid_settings_matrix(tmp_path,change):
    image=tmp_path/'scan.nii.gz';image.write_bytes(b'synthetic: metadata not required for explicit CT')
    path=tmp_path/'routes.json'
    profile={'model_bundle':'model','protocol_manifest':'manifest.csv','device':'cpu'}
    config={'schema_version':1,'routes':{'CT':profile}}
    extra=[]
    if change=='object':config=[]
    elif change=='schema':config['schema_version']=True
    elif change=='default':config['default_modality']='MRI_T2'
    elif change=='profile':profile['unknown']=True
    elif change=='mri-policy':profile['mri_release_policy']='policy'
    elif change=='device':profile['device']='bad'
    elif change=='workers':profile['export_workers']=True
    elif change=='tta':profile['disable_tta']='false'
    elif change=='missing-route':config['routes']={'MRI_T2':profile}
    elif change=='strategy':profile['inference_strategy']='ensemble'
    elif change=='explicit-strategy':extra=['--inference-strategy','ensemble']
    elif change=='empty-path':profile['model_bundle']=''
    elif change=='explicit-path':extra=['--model-bundle',str(tmp_path/'different')]
    elif change=='tta-conflict':extra=['--disable-tta']
    path.write_text(json.dumps(config))
    args=build_parser().parse_args(['infer','--input',str(image),'--output',str(tmp_path/'out.nii.gz'),'--config',str(path),'--modality','CT',*extra])
    args._provided_options={x for x in extra if x.startswith('--')}
    with pytest.raises(ValueError):routing.configure_inference(args)


@pytest.mark.parametrize('content', ['[]','{"duplicate":1,"duplicate":2}'])
def test_route_file_json_must_be_unique_object(tmp_path,content):
    path=tmp_path/'json';path.write_text(content)
    with pytest.raises(ValueError):routing._read_object(path,limit=100)
    with pytest.raises(ValueError,match='too large'):routing._read_object(path,limit=1)


@pytest.mark.parametrize('failure',[False,True])
def test_packaged_comparator_orchestration(package,monkeypatch,failure):
    image=nib.Nifti1Image(np.zeros((3,4,5),dtype=np.uint8),np.eye(4));image.header.set_xyzt_units('mm')
    def execute(argv,**kwargs):
        if failure:return SimpleNamespace(returncode=1,stderr='synthetic error',stdout='')
        work=Path(argv[-2]);nib.save(image,work/'pancreas.nii.gz');(work/'backend.json').write_text('{"network":"DENIED"}')
        return SimpleNamespace(returncode=0)
    from pansegai.inference.cancellation import RunCancellation
    monkeypatch.setattr(RunCancellation,'run',lambda self,argv,**kw:execute(argv,**kw))
    backend=pretrained.PackagedTotalSegmentatorBackend(package,'CT')
    if failure:
        with pytest.raises(RuntimeError,match='synthetic error'):backend.predict(image,device='cpu')
    else:
        result=backend.predict(image,device='cpu')
        assert result.provenance['network']=='DENIED' and result.mask.shape==image.shape
    with pytest.raises(ValueError,match='CPU only'):backend.predict(image,device='cuda')
    image.header.set_xyzt_units('unknown')
    with pytest.raises(ValueError,match='millimetre'):backend.predict(image,device='cpu')


def test_packaged_comparator_unknown_modality_and_missing_runtime(package,monkeypatch):
    with pytest.raises(ValueError,match='Unsupported'):pretrained.load_binding(package,'MRI_T1')
    from importlib.metadata import PackageNotFoundError
    def missing(name):raise PackageNotFoundError(name)
    monkeypatch.setattr(pretrained,'version',missing)
    with pytest.raises(ValueError,match='pinned comparator'):pretrained.load_binding(package,'CT')
