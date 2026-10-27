from pathlib import Path
import json
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import pansegai.web.routing as routing

def config(tmp_path,**changes):
    data={'schema_version':1,'default_modality':'CT','routes':{'CT':{'model_bundle':'ct','protocol_manifest':'ct.csv'},'MRI_T2':{'model_bundle':'mri/fold_0','protocol_manifest':'mri.csv','mri_release_policy':'mri/policy.json'}}};data.update(changes)
    p=tmp_path/'routes.json';p.write_text(json.dumps(data));return p

def test_routed_health_and_requests_use_separate_factories_and_shared_lock(tmp_path,monkeypatch):
    calls=[]
    def factory(**options):
        calls.append(options);app=FastAPI();modality='MRI_T2' if options['mri_review'] else 'CT'
        app.state.readiness=lambda:{'ready':True,'default_modality':modality}
        @app.get('/healthz')
        def health():return app.state.readiness()
        @app.get('/api/models')
        def models():return {'modality':modality}
        return app
    monkeypatch.setattr(routing,'create_fold2_app',factory)
    c=TestClient(routing.create_routed_app(config(tmp_path),output_root=tmp_path/'output'))
    h=c.get('/healthz').json();assert h['modality_routes']=={'CT':'/ct','MRI_T2':'/mri'} and h['shared_inference_limit']==1
    assert c.get('/ct/api/models').json()['modality']=='CT'
    assert c.get('/mri/api/models').json()['modality']=='MRI_T2'
    assert c.post('/api/infer').status_code==404
    assert calls[0]['shared_inference_lock'] is calls[1]['shared_inference_lock']
    assert calls[0]['mri_release_policy'] is None and calls[1]['mri_release_policy']==tmp_path/'mri/policy.json'
    assert c.get('/live.js').status_code==200
    assert c.get('/surface.js').status_code==200
    assert c.get('/surface.css').status_code==200

def test_bad_routes_and_ct_policy_are_refused(tmp_path):
    for routes in [{},{'MRI_T1':{}},{'CT':{'model_bundle':'ct','protocol_manifest':'ct.csv','mri_release_policy':'wrong'}}]:
        with pytest.raises(ValueError):routing.create_routed_app(config(tmp_path,routes=routes),output_root=tmp_path/'output')
