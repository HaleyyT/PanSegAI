"""Model-specific settings, exposure and cancellation stay distinct from nnU-Net."""
import json
from types import SimpleNamespace
import pytest
from test_web_device_selection import client
import pansegai.web.app as web
from pansegai.inference.registry import get_model
from pansegai.inference.cancellation import InferenceCancelled


@pytest.mark.parametrize('device,fast', [('cpu','false'),('cuda','true')])
def test_total_web_routes_settings_and_reference_free_metrics(client, monkeypatch, device, fast):
    api, calls = client
    monkeypatch.setattr(web,'require_web_selection',lambda model,modality:get_model(model,modality))
    def choose(value, *, allow_mps):
        assert not allow_mps
        return value
    monkeypatch.setattr(web,'choose_device',choose)
    monkeypatch.setattr(web,'classify_upload',lambda *a,**kw:{'training_exposure':'HELD_OUT_BY_FOLD_2','mode':'general'})
    received=[]
    monkeypatch.setattr(web,'TotalSegmentatorBackend',lambda **kw:received.append(kw) or SimpleNamespace())
    response=api.post('/api/infer',data={'case_id':'scan','model':'totalsegmentator','mode':'general','device':device,'totalseg_fast':fast},files={'image':('scan.nii',b'fixture')})
    assert response.status_code==200,response.text
    data=response.json()
    assert calls==[device]
    assert received[0]['fast']==(fast=='true')
    assert received[0]['cancellation'] is not None
    assert data['upload_context']['training_exposure']=='UNKNOWN_PRETRAINING_EXPOSURE'
    assert data['provenance']['model_selection']['fold'] is None
    assert data['provenance']['model_selection']['checkpoint_sha256'] is None
    assert data['metrics']['prediction_volume_ml']==1
    assert 'dice' not in data['metrics']


def test_total_cannot_claim_verified_fold_exposure(client,monkeypatch):
    api,calls=client
    monkeypatch.setattr(web,'require_web_selection',lambda m,v:get_model(m,v))
    response=api.post('/api/infer',data={'case_id':'scan','model':'totalsegmentator','device':'cpu','mode':'verified'},files={'image':('scan.nii',b'fixture')})
    assert response.status_code==400
    assert 'pretraining' in response.json()['detail']
    assert not calls


def test_total_cancel_publishes_no_result(client,monkeypatch):
    api,_=client
    monkeypatch.setattr(web,'require_web_selection',lambda m,v:get_model(m,v))
    monkeypatch.setattr(web,'classify_upload',lambda *a,**kw:{'mode':'general'})
    def cancelled(*a,**kw):
        raise InferenceCancelled('cancelled')
    monkeypatch.setattr(web,'run_inference',cancelled)
    response=api.post('/api/infer',data={'case_id':'scan','model':'totalsegmentator','device':'cpu','mode':'general'},files={'image':('scan.nii',b'fixture')})
    assert response.status_code==499
    assert api.get('/api/results').json()==[]
