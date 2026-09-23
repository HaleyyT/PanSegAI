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
    monkeypatch.setattr(web, 'NNUNetV2Backend', lambda *args, **kw: object())
    monkeypatch.setattr(web, 'render_demo_views', lambda **kw: kw['output_dir'].mkdir())
    monkeypatch.setattr(web, 'export_slice_stack', lambda *args: {'count': 1})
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
