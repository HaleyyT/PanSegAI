"""General-upload route tests: real NIfTI validation/rendering, stub model only."""
import csv
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient
import pansegai.web.app as web
from pansegai.inference.backends import BackendResult
from pansegai.inference.fold2 import sha256_file


def volume(path, *, shape=(4, 5, 6), value=10, affine=None):
    nib.save(nib.Nifti1Image(np.full(shape, value, dtype=np.float32), np.eye(4) if affine is None else affine), path)
    return path


@pytest.fixture
def upload_api(tmp_path, monkeypatch):
    image = volume(tmp_path/'new_scan.nii')
    locked = volume(tmp_path/'locked.nii', value=20)
    manifest = tmp_path/'manifest.csv'
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['case_id','role','cv_fold','image_sha256'])
        writer.writeheader()
        writer.writerow(dict(case_id='training_case', role='development', cv_fold='0', image_sha256='training'))
        writer.writerow(dict(case_id='locked_case', role='internal_test', cv_fold='', image_sha256=sha256_file(locked)))
    contract = {'target_mapping': {'0':0,'1':1,'2':1}, 'target_mapping_version':'union', 'frozen_manifest_sha256':sha256_file(manifest)}
    model = tmp_path/'model'; model.mkdir()
    (model/'fold_2_run_contract.json').write_text(json.dumps(contract))
    seen = []
    class Backend:
        def __init__(self, *args, **kwargs):
            self.demo_case_id = kwargs.get('demo_case_id')
        def _load_contract(self):
            return contract, model, model/'checkpoint_final.pth'
        def predict(self, image, *, device):
            seen.append(self.demo_case_id)
            data = np.zeros(image.shape, dtype=np.uint8); data[1:3,1:4,1:5] = 1
            return BackendResult(nib.Nifti1Image(data, image.affine), {'name':'fixture','fold':2})
    monkeypatch.setattr(web, 'NNUNetV2Backend', Backend)
    app = web.create_fold2_app(model_root=model, protocol_manifest=manifest, output_root=tmp_path/'out', device='cpu')
    return TestClient(app), image, locked, seen


def post(api, image, *, reference=None, case_id='arbitrary_case', mode='general'):
    files = {'image': (image.name, image.read_bytes())}
    if reference: files['reference'] = (reference.name, reference.read_bytes())
    return api.post('/api/infer', data={'case_id':case_id, 'mode':mode, 'device':'cpu'}, files=files)


def test_general_unknown_scan_without_reference(upload_api):
    api, image, _, seen = upload_api
    r = post(api, image)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data['case_id']=='arbitrary_case'
    assert data['metrics']['predicted_foreground_voxels'] > 0
    assert data['metrics']['prediction_volume_ml'] > 0
    assert data['metrics']['predicted_component_count'] >= 1
    assert 'dice' not in data['metrics']
    assert 'hd95_mm' not in data['metrics']
    assert data['reference_present'] is False
    assert data['upload_context']['training_exposure']=='UNKNOWN'
    assert data['slice_stack']['count']==6
    assert not data['slice_stack']['reference_present']
    assert seen == [None]
    assert api.get(data['mask']).status_code==200
    assert api.get(data['metadata']).json()['upload_context']==data['upload_context']
    assert api.get('/api/results').json()[0]['label'].startswith('arbitrary_case')


def test_general_compressed_scan_with_raw_reference(upload_api, tmp_path):
    api, _, _, seen = upload_api
    image = volume(tmp_path/'other.nii.gz')
    reference = volume(tmp_path/'reference.nii', value=2)
    original = reference.read_bytes()
    r = post(api, image, reference=reference)
    assert r.status_code==200, r.text
    assert r.json()['metrics']['dice'] is not None
    assert r.json()['slice_stack']['reference_present']
    assert reference.read_bytes()==original
    assert seen==[None]


def test_lazy_3d_surface_saved_restore_download_and_no_new_inference(upload_api):
    api, image, _, seen = upload_api
    data = post(api, image).json()
    mask_before = api.get(data['mask']).content
    metadata_before = api.get(data['metadata']).content
    mesh = api.get(data['surface_url'])
    assert mesh.status_code == 200, mesh.text
    assert mesh.json()['foreground_voxels'] == data['metrics']['predicted_foreground_voxels']
    assert mesh.json()['mask_sha256'] == api.get(data['metadata']).json()['output']['sha256']
    assert mesh.json()['indices']
    report = api.get(data['surface_download_url'])
    assert report.status_code == 200
    assert 'attachment;' in report.headers['content-disposition']
    assert '<script id="surface-data"' in report.text
    restored = api.get(api.get('/api/results').json()[0]['url']).json()
    assert restored['surface_url'] == data['surface_url']
    assert api.get(data['mask']).content == mask_before
    assert api.get(data['metadata']).content == metadata_before
    assert seen == [None], 'Viewing or downloading a surface must never invoke the model'
    assert api.get('/surface.js').status_code == api.get('/surface.css').status_code == 200


def test_3d_hash_tampering_refused_without_breaking_saved_slices(upload_api, tmp_path):
    api, image, _, seen = upload_api
    data = post(api, image).json()
    mask = next((tmp_path/'out').glob('*/prediction.nii.gz'))
    volume(mask, value=0)
    response = api.get(data['surface_url'])
    assert response.status_code == 400
    assert 'SHA-256' in response.json()['detail']
    assert api.get(data['axial']).status_code == 200
    assert seen == [None]


@pytest.mark.parametrize('kind', ['4d','nan','fractional_reference','mismatched_reference','invalid_file'])
def test_invalid_upload_rejected_before_model(upload_api, tmp_path, kind):
    api, image, _, seen = upload_api
    reference = None
    if kind=='4d': image=volume(tmp_path/'bad.nii', shape=(2,2,2,2))
    elif kind=='nan': image=volume(tmp_path/'bad.nii', value=float('nan'))
    elif kind=='invalid_file':
        image=tmp_path/'bad.nii'; image.write_bytes(b'not a NIfTI')
    elif kind=='fractional_reference': reference=volume(tmp_path/'ref.nii', value=1.5)
    elif kind=='mismatched_reference': reference=volume(tmp_path/'ref.nii', affine=np.diag([2,1,1,1]))
    r=post(api,image,reference=reference)
    assert r.status_code==400, r.text
    assert not seen


@pytest.mark.parametrize('by_name', [True,False])
def test_known_locked_cases_rejected(upload_api, by_name):
    api, image, locked, seen=upload_api
    r=post(api,image if by_name else locked,case_id='locked_case' if by_name else 'renamed')
    assert r.status_code==400
    assert 'locked' in r.json()['detail']
    assert not seen


def test_general_upload_does_not_relax_verified_mode(upload_api):
    api,image,_,seen=upload_api
    r=post(api,image,mode='verified')
    assert r.status_code==400
    assert not seen


def test_case_label_cannot_inject_paths_or_markup(upload_api):
    api,image,_,seen=upload_api
    assert post(api,image,case_id='../<script>').status_code==400
    assert not seen


@pytest.mark.parametrize('fold,status', [('0','SEEN_BY_FOLD_2'),('2','HELD_OUT_BY_FOLD_2')])
def test_exposure_requires_content_identity_not_case_label(tmp_path, fold, status):
    from pansegai.inference.uploads import classify_upload
    image=volume(tmp_path/'scan.nii')
    manifest=tmp_path/'manifest.csv'
    manifest.write_text('case_id,role,cv_fold,image_sha256\nknown_case,development,'+fold+','+sha256_file(image)+'\n')
    contract={'frozen_manifest_sha256':sha256_file(manifest)}
    result=classify_upload(image,case_id='renamed',original_filename='renamed.nii',protocol_manifest=manifest,contract=contract)
    assert result['training_exposure']==status
    changed=volume(tmp_path/'changed.nii',value=11)
    result=classify_upload(changed,case_id='known_case',original_filename='known_case.nii',protocol_manifest=manifest,contract=contract)
    assert result['training_exposure']=='UNKNOWN'
    manifest.write_text(manifest.read_text()+'\n')
    with pytest.raises(ValueError,match='manifest hash'):
        classify_upload(image,case_id='renamed',original_filename='renamed.nii',protocol_manifest=manifest,contract=contract)
