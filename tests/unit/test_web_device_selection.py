"""Hardware-independent checks of browser-to-inference device selection."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
import pansegai.web.app as web


@pytest.fixture
def client(tmp_path, monkeypatch):
    model = tmp_path / 'model'
    model.mkdir()
    contract = {'target_mapping': {'0': 0, '1': 1, '2': 1},
                'target_mapping_version': 'union'}
    (model / 'fold_2_run_contract.json').write_text(json.dumps(contract))
    # Source-only test bundles need not include decorative prototype assets.
    original_static = web.StaticFiles
    monkeypatch.setattr(web, 'StaticFiles', lambda **kw: original_static(**kw, check_dir=False))
    monkeypatch.setattr(web, 'validate_fold2_demo_request', lambda **kw: SimpleNamespace(
        contract=contract, model_root=model, manifest_row={}))
    monkeypatch.setattr(web, 'NNUNetV2Backend', lambda *args, **kw: SimpleNamespace(_load_contract=lambda: None))
    monkeypatch.setattr(web, 'render_demo_views', lambda **kw: kw['output_dir'].mkdir())
    monkeypatch.setattr(web, 'export_slice_stack', lambda *args: {'count': 1})
    monkeypatch.setattr(web, 'prediction_metrics', lambda *args: {'prediction_volume_ml': 1.0, 'predicted_foreground_voxels': 1000, 'predicted_component_count': 1})
    seen = []
    def infer(image, prediction, **kw):
        seen.append(kw['device'])
        prediction.write_bytes(b'fixture')
        prediction.with_name('prediction.json').write_text('{}')
    monkeypatch.setattr(web, 'run_inference', infer)
    app = web.create_fold2_app(model_root=model, protocol_manifest=tmp_path/'manifest.csv',
                              output_root=tmp_path/'results', device='cpu')
    return TestClient(app), seen


@pytest.mark.parametrize('requested,resolved', [('cuda', 'cuda'), ('mps', 'mps'), ('cpu', 'cpu'), ('auto', 'mps')])
def test_browser_selection_reaches_inference(client, monkeypatch, requested, resolved):
    api, seen = client
    monkeypatch.setattr(web, 'choose_device', lambda value, **kw: resolved if value == requested else 'cpu')
    response = api.post('/api/infer', data={'case_id': 'pancreas_004', 'device': requested},
                        files={'image': ('ct.nii.gz', b'fixture')})
    assert response.status_code == 200, response.text
    assert seen == [resolved]
    assert response.json()['device'] == resolved
    assert response.json()['requested_device'] == requested


def test_missing_selection_keeps_server_default(client, monkeypatch):
    api, seen = client
    monkeypatch.setattr(web, 'choose_device', lambda value, **kw: value)
    response = api.post('/api/infer', data={'case_id': 'pancreas_004'},
                        files={'image': ('ct.nii.gz', b'fixture')})
    assert response.status_code == 200
    assert seen == ['cpu']


@pytest.mark.parametrize('value,error', [('mps', RuntimeError('MPS unavailable')), ('invalid', ValueError('Invalid device'))])
def test_rejects_device_before_inference(client, monkeypatch, value, error):
    api, seen = client
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(web, 'choose_device', fail)
    response = api.post('/api/infer', data={'case_id': 'pancreas_004', 'device': value},
                        files={'image': ('ct.nii.gz', b'fixture')})
    assert response.status_code == 400
    assert not seen


def test_health_reports_disabled_gpu(client, monkeypatch):
    api, _ = client
    def choose(value, **kw):
        if value == 'cuda':
            raise RuntimeError('CUDA unavailable')
        return 'mps' if value == 'auto' else value
    monkeypatch.setattr(web, 'choose_device', choose)
    data = api.get('/healthz').json()
    options = {option['value']: option for option in data['devices']}
    assert not options['cuda']['available']
    assert options['auto']['resolved'] == 'mps'
    assert options['mps']['available']


def test_uncompressed_upload_preserves_bytes_and_nifti_encoding(tmp_path):
    from io import BytesIO
    import nibabel as nib
    import numpy as np
    from fastapi import UploadFile
    for suffix in ('.nii', '.nii.gz', '.NII.GZ'):
        source = tmp_path / ('original' + suffix.lower())
        nib.save(nib.Nifti1Image(np.ones((3, 4, 5), dtype=np.int16), np.eye(4)), source)
        original = source.read_bytes()
        saved = web._save_upload(UploadFile(filename='original' + suffix, file=BytesIO(original)), tmp_path/'upload.nii.gz')
        assert saved.name == 'upload' + suffix.lower()
        assert saved.read_bytes() == original
        assert nib.load(saved).shape == (3, 4, 5)


def test_no_reference_and_saved_restore_record(client, monkeypatch):
    api, _ = client
    monkeypatch.setattr(web, 'choose_device', lambda value, **kw: 'cpu')
    response = api.post('/api/infer', data={'case_id': 'pancreas_004'},
                        files={'image': ('ct.nii', b'fixture')})
    data = response.json()
    assert response.status_code == 200
    assert data['metrics']['prediction_volume_ml'] == 1.0
    assert 'dice' not in data['metrics']
    assert data['reference_present'] is False
    assert data['result_kind'] == 'fresh'
    metadata = api.get(data['metadata']).json()
    assert Path(metadata['output']['mask_path']).is_file()
    assert 'not retained' in metadata['artifact_retention']['input']
    assert data['runtime_seconds'] >= 0
    records = api.get('/api/results').json()
    assert len(records) == 1
    assert api.get(records[0]['url']).json() == data
    assert api.get(data['metadata']).status_code == 200


def test_inference_failure_releases_single_run_lock(client, monkeypatch):
    api, _ = client
    monkeypatch.setattr(web, 'choose_device', lambda value, **kw: 'cpu')
    original = web.run_inference
    def fail(*args, **kwargs):
        raise RuntimeError('fixture failure')
    monkeypatch.setattr(web, 'run_inference', fail)
    payload = {'data': {'case_id': 'pancreas_004'}, 'files': {'image': ('ct.nii', b'fixture')}}
    assert api.post('/api/infer', **payload).status_code == 400
    assert api.get('/api/results').json() == []
    monkeypatch.setattr(web, 'run_inference', original)
    assert api.post('/api/infer', **payload).status_code == 200


def test_health_remains_available_and_second_run_rejected(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    api, _ = client
    monkeypatch.setattr(web, 'choose_device', lambda value, **kw: 'cpu')
    entered, release = Event(), Event()
    original = web.run_inference
    def wait(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(web, 'run_inference', wait)
    payload = {'data': {'case_id': 'pancreas_004'}, 'files': {'image': ('ct.nii', b'fixture')}}
    with ThreadPoolExecutor() as pool:
        first = pool.submit(api.post, '/api/infer', **payload)
        try:
            assert entered.wait(5)
            assert api.get('/healthz').status_code == 200
            assert api.post('/api/infer', **payload).status_code == 409
        finally:
            release.set()
        assert first.result().status_code == 200


@pytest.mark.parametrize('requested,disabled', [('true', False), ('false', True)])
def test_tta_choice_reaches_backend(client, monkeypatch, requested, disabled):
    api, _ = client
    settings = []
    monkeypatch.setattr(web, 'choose_device', lambda *a, **kw: 'cpu')
    def backend(*args, **kwargs):
        settings.append(kwargs['disable_tta'])
        return SimpleNamespace()
    monkeypatch.setattr(web, 'NNUNetV2Backend', backend)
    response = api.post('/api/infer', data={'case_id': 'pancreas_004', 'tta': requested}, files={'image': ('ct.nii', b'fixture')})
    assert response.status_code == 200, response.text
    assert settings == [disabled]


@pytest.mark.parametrize('disabled', [False, True])
def test_tta_omission_keeps_launch_default(client, monkeypatch, tmp_path, disabled):
    api, _ = client
    settings = []
    def backend(*args, **kwargs):
        if 'disable_tta' in kwargs:
            settings.append(kwargs['disable_tta'])
        return SimpleNamespace(_load_contract=lambda: None)
    monkeypatch.setattr(web, 'NNUNetV2Backend', backend)
    monkeypatch.setattr(web, 'choose_device', lambda *a, **kw: 'cpu')
    api = TestClient(web.create_fold2_app(model_root=tmp_path/'model', protocol_manifest=tmp_path/'manifest.csv', output_root=tmp_path/'default-results', device='cpu', disable_tta=disabled))
    assert api.get('/healthz').json()['test_time_augmentation_enabled'] is not disabled
    response = api.post('/api/infer', data={'case_id': 'pancreas_004'}, files={'image': ('ct.nii', b'fixture')})
    assert response.status_code == 200, response.text
    assert settings == [disabled]


def test_invalid_tta_rejected_before_inference(client):
    api, seen = client
    response = api.post('/api/infer', data={'case_id': 'pancreas_004', 'tta': 'maybe'}, files={'image': ('ct.nii', b'fixture')})
    assert response.status_code == 422
    assert not seen


def test_old_reference_free_result_gets_prediction_measurements(client, monkeypatch, tmp_path):
    api, _ = client
    monkeypatch.setattr(web, 'choose_device', lambda *a, **kw: 'cpu')
    data = api.post('/api/infer', data={'case_id': 'pancreas_004'}, files={'image': ('ct.nii', b'fixture')}).json()
    path = next((tmp_path/'results').glob('*/response.json'))
    data['metrics'] = None
    path.write_text(json.dumps(data))
    restored = api.get(api.get('/api/results').json()[0]['url']).json()
    assert restored['metrics']['prediction_volume_ml'] == 1.0
    assert 'dice' not in restored['metrics']
    assert json.loads(path.read_text())['metrics'] is None  # Original record preserved.


def test_cancel_matching_run_cleans_output_and_allows_restart(client, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    api, _ = client
    entered = Event()
    controls = []
    monkeypatch.setattr(web, 'choose_device', lambda *a, **kw: 'cpu')
    def backend(*args, **kwargs):
        controls.append(kwargs['cancellation'])
        return SimpleNamespace(cancellation=kwargs['cancellation'])
    monkeypatch.setattr(web, 'NNUNetV2Backend', backend)
    original = web.run_inference
    def wait_for_cancel(image, prediction, **kwargs):
        entered.set()
        assert kwargs['backend'].cancellation.event.wait(5)
        kwargs['backend'].cancellation.check()
    monkeypatch.setattr(web, 'run_inference', wait_for_cancel)
    token = 'a' * 32
    payload = {'data': {'case_id': 'pancreas_004', 'run_token': token}, 'files': {'image': ('ct.nii.gz', b'fixture')}}
    with ThreadPoolExecutor() as pool:
        future = pool.submit(api.post, '/api/infer', **payload)
        assert entered.wait(5)
        assert api.get(f'/api/infer/{token}/status').json()['active']
        assert api.post('/api/infer/' + 'b'*32 + '/cancel').status_code == 409
        assert not controls[0].event.is_set()
        assert api.post(f'/api/infer/{token}/cancel').json()['status'] == 'cancelling'
        assert future.result(timeout=5).status_code == 499
    assert api.get('/api/results').json() == []
    assert list((tmp_path/'results').iterdir()) == []
    assert not api.get(f'/api/infer/{token}/status').json()['active']
    monkeypatch.setattr(web, 'run_inference', original)
    assert api.post('/api/infer', **payload).status_code == 200
    assert api.post(f'/api/infer/{token}/cancel').status_code == 409


def test_cancel_during_export_removes_partial_result(client, monkeypatch, tmp_path):
    api, _ = client
    controls = []
    monkeypatch.setattr(web, 'choose_device', lambda *a, **kw: 'cpu')
    monkeypatch.setattr(web, 'NNUNetV2Backend', lambda *a, **kw: controls.append(kw['cancellation']) or SimpleNamespace())
    def partial_export(*args):
        (args[-1] / 'partial.png').write_bytes(b'partial')
        controls[0].event.set()
        return {'count': 1}
    monkeypatch.setattr(web, 'export_slice_stack', partial_export)
    response = api.post('/api/infer', data={'case_id': 'pancreas_004'}, files={'image': ('ct.nii.gz', b'fixture')})
    assert response.status_code == 499
    assert list((tmp_path/'results').iterdir()) == []
