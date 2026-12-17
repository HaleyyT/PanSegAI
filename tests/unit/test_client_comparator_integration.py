"""Synthetic client release integration; no trained-model inference is claimed."""
import hashlib
import io
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pansegai.cli import entrypoint, client
from pansegai.inference import pretrained, client_models
from pansegai.inference.backends import BackendResult
from test_client_release_workflow import release


@pytest.fixture
def comparator(release, tmp_path, monkeypatch):
    root = tmp_path / 'totalsegmentator'
    files = {}
    for task in [291, 292, 293, 294, 295, 298, 850, 851]:
        path = root / f'weights/Dataset{task:03d}_SYNTHETIC/fold_0/checkpoint_final.pth'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'SYNTHETIC NOT A MODEL')
        files[path.relative_to(root / 'weights').as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    binding = {'schema_version': 1, 'task_ids': {'CT': [291,292,293,294,295], 'MRI_T2': [850,851]},
               'files': files, 'tasks': {'CT': 'total', 'MRI_T2': 'total_mr'},
               'new_CPU_package_profile': {'torch': 'SYNTHETIC'}}
    path = root / 'pretrained_model.json'
    path.write_text(json.dumps(binding))
    monkeypatch.setattr(pretrained, 'ACCEPTED', hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(pretrained, 'version', lambda name: '2.18.0' if name == 'TotalSegmentator' else 'SYNTHETIC')
    monkeypatch.setenv('PANSEGAI_OFFLINE_GUARD_ACTIVE', '1')
    monkeypatch.delenv('PANSEGAI_ROUTES_CONFIG', raising=False)
    monkeypatch.setattr(entrypoint, 'managed_routes', lambda: release)
    monkeypatch.setattr(entrypoint, 'enable_offline', lambda root: None)
    return root


def scan_file(tmp_path, modality):
    scan = tmp_path / 'scan.nii.gz'
    image = nib.Nifti1Image(np.arange(60, dtype=np.float32).reshape(3,4,5), np.eye(4))
    image.header.set_xyzt_units('mm')
    nib.save(image, scan)
    (tmp_path / 'scan.json').write_text(json.dumps({'schema_version':1, 'modality':modality,
                                                  'input_sha256':hashlib.sha256(scan.read_bytes()).hexdigest()}))
    return scan


def synthetic_predict(calls, *, corrupt=False):
    def predict(self, image, *, device):
        binding, _ = pretrained.load_binding(self.bundle_root, self.modality)
        identity = client_models.comparator_identity(binding, self.modality)
        calls.append((self.modality, device))
        return BackendResult(nib.Nifti1Image((np.asanyarray(image.dataobj)>30).astype(np.uint8), image.affine, image.header),
            {'name':'totalsegmentator', 'package_version':'2.18.0', 'task':identity['task'],
             'checkpoint_hashes':{} if corrupt else identity['checkpoint_hashes'],
             'network':'DENIED', 'usage_telemetry':False}, frozenset({0,1}))
    return predict


@pytest.mark.parametrize('modality', ['CT', 'MRI_T2'])
@pytest.mark.parametrize('selector', ['--model', '--backend'])
def test_managed_comparator_writes_verified_identity_and_progress(comparator, release, tmp_path, monkeypatch, capsys, modality, selector):
    calls=[]
    monkeypatch.setattr(pretrained.PackagedTotalSegmentatorBackend, 'predict', synthetic_predict(calls))
    progress=tmp_path/'progress.jsonl'
    monkeypatch.setenv('PANSEGAI_PROGRESS_FILE', str(progress))
    out=tmp_path/'comparator result'
    assert entrypoint.main([str(scan_file(tmp_path,modality)), '--out',str(out),selector,'totalsegmentator']) == 0
    record=json.loads((out/'run-receipt.json').read_text())
    identity=record['model_identity']
    assert record['status']=='SUCCESS' and record['checkpoint_sha256'] is None
    assert identity['task']==('total' if modality=='CT' else 'total_mr')
    assert len(identity['checkpoint_hashes'])==(5 if modality=='CT' else 2)
    assert calls==[(modality,'cpu')]
    assert (out/'scan_report/index.html').is_file()
    text=capsys.readouterr().out
    assert 'upstream components, fold 0' in text and 'Checkpoint' not in identity['strategy']
    events=[json.loads(line) for line in progress.read_text().splitlines()]
    assert len(events)>=8  # all four actual stage starts/completions


@pytest.mark.parametrize('problem', ['missing', 'tampered', 'wrong_runtime', 'uncertain', 'recipe', 'conflict'])
def test_comparator_refuses_without_predicting(comparator, release, tmp_path, monkeypatch, problem):
    scan=scan_file(tmp_path,'MRI_T2')
    if problem=='missing': (comparator/'pretrained_model.json').unlink()
    if problem=='tampered': next((comparator/'weights').rglob('*.pth')).write_bytes(b'CORRUPT')
    if problem=='wrong_runtime': monkeypatch.setattr(pretrained,'version',lambda name:'WRONG')
    if problem=='uncertain': (tmp_path/'scan.json').unlink()
    monkeypatch.setattr(pretrained.PackagedTotalSegmentatorBackend,'predict',lambda *a,**k:pytest.fail('Unsafe request reached predictor'))
    flags=['--enable-tta'] if problem=='recipe' else ['--backend','nnunetv2'] if problem=='conflict' else []
    out=tmp_path/'rejected'
    assert entrypoint.main([str(scan),'--out',str(out),'--model','totalsegmentator',*flags])==2
    assert not list(out.glob('*pancreas.nii.gz'))


def test_changed_component_receives_failed_receipt(comparator, release, tmp_path, monkeypatch):
    monkeypatch.setattr(pretrained.PackagedTotalSegmentatorBackend,'predict',synthetic_predict([],corrupt=True))
    out=tmp_path/'wrong identity'
    assert entrypoint.main([str(scan_file(tmp_path,'CT')),'--out',str(out),'--model','totalsegmentator'])==1
    assert json.loads((out/'run-receipt.json').read_text())['status']=='FAILED'


@pytest.mark.parametrize('modality', ['CT','MRI_T2'])
def test_packaged_web_uses_same_offline_comparator(comparator, release, tmp_path, monkeypatch, modality):
    import pansegai.web.app as web
    # Device discovery is separately tested. This bounded synthetic test uses CPU
    # only and does not import a GPU runtime or execute a trained model.
    monkeypatch.setattr(web,'device_options',lambda:[])
    calls=[]
    monkeypatch.setattr(pretrained.PackagedTotalSegmentatorBackend,'predict',synthetic_predict(calls))
    model_root=Path(json.loads(release.read_text())['routes'][modality]['model_bundle'])
    app=web.create_fold2_app(model_root=model_root,protocol_manifest=model_root/'manifest.csv',output_root=tmp_path/'web',device='cpu',mri_review=modality=='MRI_T2')
    browser=TestClient(app)
    row=next(m for m in browser.get('/api/models',params={'modality':modality}).json()['models'] if m['id']=='totalsegmentator')
    assert row['available'] and row['packaged_comparator'] and row['devices']==['cpu']
    scan=scan_file(tmp_path,modality)
    response=browser.post('/api/infer',data={'case_id':'SYNTHETIC','model':'totalsegmentator','modality':modality,'mode':'general','device':'cpu'},files={'image':('scan.nii.gz',scan.read_bytes())})
    assert response.status_code==200,response.text
    output=response.json()
    assert output['result_kind']=='fresh' and calls==[(modality,'cpu')]
    assert output['provenance']['model_selection']['binding_sha256']==pretrained.ACCEPTED
    assert output['upload_context']['training_exposure']=='UNKNOWN_PRETRAINING_EXPOSURE'
    assert browser.get(output['mask']).status_code==200
    assert browser.get(output['viewer']).status_code==200
    assert browser.post('/api/infer',data={'case_id':'BAD','model':'totalsegmentator','modality':modality,'mode':'general','device':'cuda'},files={'image':('scan.nii.gz',b'refuse before parsing')}).status_code==400
    assert len(calls)==1
