"""Prevent pending models and MRI requests from silently using the CT adapter."""
import json
import pytest
from types import SimpleNamespace
from test_web_device_selection import client
from pansegai.cli.main import main
from pansegai.inference.registry import get_model, model_catalog


def test_model_capabilities_are_modality_specific():
    assert get_model('nnunet', 'CT').devices == ('cpu', 'cuda', 'mps')
    assert get_model('totalsegmentator', 'MRI_T2').devices == ('cpu', 'cuda')
    with pytest.raises(ValueError):
        get_model('nnunet', 'MRI_T1')
    assert not any(m['available'] for m in model_catalog(modality='MRI_T2', interface='web', nnunet_ready=True))


def test_web_catalog_describes_binding_and_pending_options(client, monkeypatch):
    import pansegai.web.app as web
    monkeypatch.setattr(web, 'device_options', lambda: [{'value':'cpu','available':True}])
    api, _ = client
    data = api.get('/api/models?modality=CT').json()
    assert data['schema_version'] == 1
    models = {m['id']: m for m in data['models']}
    assert set(models) == {'pansegai', 'nnunet', 'totalsegmentator'}
    assert models['nnunet']['available']
    assert 'binding' in models['nnunet']
    assert not models['pansegai']['available']
    if models['totalsegmentator']['available']:
        assert 'Training overlap is unknown' in models['totalsegmentator']['reason']
    assert not any(m['available'] for m in api.get('/api/models?modality=MRI_T2').json()['models'])
    assert api.get('/api/models?modality=MRI_T1').status_code == 400


@pytest.mark.parametrize('model,modality', [('pansegai', 'CT'), ('totalsegmentator', 'CT'), ('nnunet', 'MRI_T2'), ('unknown', 'CT')])
def test_unavailable_or_forged_selection_cannot_run(client, model, modality):
    api, calls = client
    response = api.post('/api/infer', data={'case_id':'scan', 'model':model, 'modality':modality}, files={'image':('scan.nii', b'fixture')})
    assert response.status_code == 400
    assert calls == []
    assert api.get('/api/results').json() == []


def test_cli_registry_json_exposes_pending_mri(capsys):
    assert main(['models', '--modality', 'MRI_T2', '--json']) == 0
    data = json.loads(capsys.readouterr().out)
    assert not any(m['available'] for m in data['models'])


@pytest.mark.parametrize('observed,status', [('selected',200), ('different',400)])
def test_checkpoint_provenance_must_match_selection(client, monkeypatch, observed, status):
    import pansegai.web.app as web
    api, _ = client
    contract = {'target_mapping':{'0':0,'1':1,'2':1},'target_mapping_version':'union',
                'checkpoint_final_sha256':'selected','fold':2}
    monkeypatch.setattr(web,'choose_device',lambda *a,**kw:'cpu')
    monkeypatch.setattr(web,'validate_fold2_demo_request',lambda **kw:SimpleNamespace(contract=contract,manifest_row={}))
    original = web.run_inference
    def predict(*args,**kwargs):
        original(*args,**kwargs)
        args[1].with_name('prediction.json').write_text(json.dumps({'backend':{'checkpoint_sha256':observed}}))
    monkeypatch.setattr(web,'run_inference',predict)
    response = api.post('/api/infer',data={'case_id':'pancreas_004','model':'nnunet','modality':'CT'},files={'image':('ct.nii',b'fixture')})
    assert response.status_code == status
    if status == 200:
        assert response.json()['provenance']['model_selection']['checkpoint_sha256']=='selected'
    else:
        assert api.get('/api/results').json() == []


@pytest.mark.parametrize('args', [['--model','pansegai'], ['--model','nnunet','--modality','MRI_T2'], ['--model','totalsegmentator','--backend','nnunetv2']])
def test_cli_refuses_pending_or_conflicting_selection(tmp_path, args, capsys):
    assert main(['infer','--input',str(tmp_path/'scan.nii.gz'),'--output',str(tmp_path/'mask.nii.gz'),*args]) == 2
    assert not (tmp_path/'mask.nii.gz').exists()
    assert 'error:' in capsys.readouterr().err


@pytest.mark.parametrize("installed,expected", [("2.18.0", True), ("2.17.0", False)])
def test_cli_and_web_require_same_totalsegmentator_version(monkeypatch, installed, expected):
    import pansegai.inference.registry as registry
    monkeypatch.setattr(registry, "find_spec", lambda name: object())
    monkeypatch.setattr(registry, "version", lambda name: installed)
    for interface in ("cli", "web"):
        record = next(m for m in registry.model_catalog(modality="CT", interface=interface) if m["id"] == "totalsegmentator")
        assert record["available"] is expected


@pytest.mark.parametrize("options,message", [
    (["--model", "nnunet", "--fast"], "--fast applies"),
    (["--model", "totalsegmentator", "--disable-tta"], "--disable-tta applies"),
    (["--model", "totalsegmentator", "--reference", "reference.nii"], "--reference requires"),
])
def test_cli_rejects_settings_it_would_ignore(tmp_path, options, message, capsys):
    assert main(["infer", "--input", str(tmp_path/"scan.nii"), "--output", str(tmp_path/"mask.nii"), *options]) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path/"mask.nii").exists()
