"""Portable MRI bindings, recorded training exclusion and offline enforcement."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_mri_release import release
from test_mri_review import bundle, sha
from pansegai.inference.mri import MRIReviewBackend
from pansegai.inference.mri_release import load_release_policy


def test_mri_binding_is_portable_without_rehashing_model_assets(bundle):
    path=bundle.root/'mri_review_contract.json'
    contract=json.loads(path.read_text())
    for key in ['checkpoint_path','results_root','trained_dataset_path','snapshot_path','preprocessing_contract_path','artifact_integrity_path']:
        contract[key]=os.path.relpath(contract[key],bundle.root)
    path.write_text(json.dumps(contract))
    resolved,_,checkpoint=MRIReviewBackend(bundle.root)._load_contract()
    assert checkpoint==Path(bundle.contract['checkpoint_path'])
    assert resolved['checkpoint_final_sha256']==bundle.contract['checkpoint_final_sha256']


def test_demo_replay_rejects_training_or_validation_exposure(release):
    policy=json.loads(release.policy.read_text());entries=[]
    for fold in range(3):
        file=release.root/f'training{fold}.json'
        file.write_text(json.dumps({'fold':fold,'checkpoint_sha256':policy['checkpoint_sha256'][str(fold)],'split':{'train':['TRAIN'],'val':['VAL']}}))
        entries.append({'path':file.name,'sha256':sha(file)})
    policy['client_demo_cases']=[{'scope':'CLIENT_DEMONSTRATION_REPLAY','case_id':'UNSEEN','training_evidence':entries,'input_sha256':'a'*64,'reference_sha256':'b'*64,'dataset':'fixture'}]
    release.policy.write_text(json.dumps(policy))
    assert load_release_policy(release.policy,release.fold0)['client_demo_cases']
    for field in ['train','val']:
        file=release.root/'training0.json';d=json.loads(file.read_text());d['split'][field]=['UNSEEN'];file.write_text(json.dumps(d))
        entries[0]['sha256']=sha(file);release.policy.write_text(json.dumps(policy))
        with pytest.raises(ValueError,match='training or validation'):load_release_policy(release.policy,release.fold0)
        d['split'][field]=[];file.write_text(json.dumps(d));entries[0]['sha256']=sha(file)


def test_offline_hook_blocks_connections_in_child_process():
    import pansegai.runtime_offline as offline
    env=os.environ.copy();env['PANSEGAI_OFFLINE']='1';env['PYTHONPATH']=str(Path(offline.__file__).parent)
    result=subprocess.run([sys.executable,'-c',"import os,socket; assert os.environ['PANSEGAI_OFFLINE_GUARD_ACTIVE']=='1'; socket.create_connection(('example.com',443))"],env=env,capture_output=True,text=True)
    assert result.returncode!=0
    assert 'Python network access is disabled' in result.stderr


@pytest.mark.skipif(not hasattr(__import__('socket'), 'AF_UNIX'), reason='Unix sockets unavailable')
def test_offline_hook_allows_local_ipc_but_blocks_internet_and_loopback():
    import pansegai.runtime_offline as offline
    env = {**os.environ, 'PANSEGAI_OFFLINE': '1', 'PYTHONPATH': str(Path(offline.__file__).parent)}
    code = '''
import socket, sys
with socket.socket(socket.AF_UNIX) as local:
    sys.audit('socket.connect', local, '/tmp/technical-audit-only-no-connection')
for family, address in [(socket.AF_INET, ('127.0.0.1', 80)),
                        (socket.AF_INET, ('192.0.2.1', 443)),
                        (socket.AF_INET6, ('::1', 80))]:
    with socket.socket(family) as connection:
        try:
            sys.audit('socket.connect', connection, address)
        except PermissionError:
            continue
        raise AssertionError('IP connection was permitted')
'''
    result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('value',[[],None,'not an object'])
def test_malformed_mri_binding_is_a_clear_validation_error(bundle,value):
    (bundle.root/'mri_review_contract.json').write_text(json.dumps(value))
    with pytest.raises(ValueError,match='JSON object'):MRIReviewBackend(bundle.root)._load_contract()


@pytest.mark.parametrize('value',[[],None,{'client_demo_cases':'invalid'}])
def test_malformed_release_policy_is_a_clear_validation_error(release,value):
    release.policy.write_text(json.dumps(value))
    with pytest.raises(ValueError):load_release_policy(release.policy,release.fold0)


def test_cpu_lock_has_no_cuda_or_unpinned_requirements():
    root=Path(__file__).resolve().parents[2]
    for line in (root/'requirements/client-cpu.txt').read_text().splitlines():
        if not line or line.startswith('#'):continue
        assert '==' in line and '+cu' not in line and 'nvidia-' not in line.lower()
