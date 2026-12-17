"""Exact client command: setup ownership, default routing and negative safety contracts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from pansegai.cli import entrypoint, local_setup
from pansegai.inference import frozen
from pansegai.inference.backends import BackendResult
from test_client_release_workflow import release
from test_client_start import project
from scripts.client_demo import client_start as start


def write(path, value):
    path.write_text(json.dumps(value))


def symlink_or_simulate_guard(path, target, monkeypatch):
    """Windows may forbid creating symlinks without admin/Developer Mode.

    In that case exercise the same guard by simulation, not a skip or a request
    to change the client's security settings. Actual Windows acceptance is separate.
    """
    try:
        path.symlink_to(target)
    except (OSError,NotImplementedError):
        original = Path.is_symlink
        monkeypatch.setattr(Path,'is_symlink',lambda self: self == path or original(self))


@pytest.fixture
def managed(project):
    root, assets, _ = project
    assert start.main(['setup']) == 0
    return root, assets, root / '.venv-client'


def test_setup_creates_byte_pinned_binding_and_cwd_cannot_choose_models(managed, tmp_path, monkeypatch):
    root, assets, env = managed
    fake = tmp_path / 'routes.json'; fake.write_text('{"do_not_use":"cwd"}')
    monkeypatch.chdir(tmp_path)
    assert local_setup.managed_routes(env) == (assets / 'handover/routes.json').resolve()
    assert json.loads((env / local_setup.BINDING).read_text())['software_root'] == str(root)


@pytest.mark.parametrize('problem', ['missing_binding', 'binding_symlink', 'binding_schema', 'duplicate',
    'binding_root', 'binding_id', 'binding_hash', 'state_schema', 'state_phase', 'state_root', 'state_hash',
    'owner', 'owner_symlink', 'source', 'script_source', 'assets_escape', 'assets_absolute', 'assets_type',
    'route_changed', 'route_symlink', 'record_list', 'record_large', 'record_invalid', 'moved'])
def test_managed_damage_never_becomes_legacy_ct(managed, tmp_path, problem, monkeypatch):
    root, assets, env = managed
    bp = env / local_setup.BINDING; sp = root / start.STATE; op = env / '.pansegai-owner.json'
    binding = json.loads(bp.read_text()); state = json.loads(sp.read_text())
    expected = 'Managed|managed|Duplicate|JSON|relative|escapes|missing or changed'
    if problem == 'missing_binding': bp.unlink()
    elif problem == 'binding_symlink': bp.unlink(); symlink_or_simulate_guard(bp,sp,monkeypatch)
    elif problem.startswith('binding_'):
        key = {'binding_schema': 'schema_version', 'binding_root': 'software_root', 'binding_id': 'environment_id', 'binding_hash': 'manifest_sha256'}[problem]
        binding[key] = True if problem == 'binding_schema' else 'changed'; write(bp, binding)
    elif problem.startswith('state_'):
        key = {'state_schema':'schema_version','state_phase':'phase','state_root':'software_root','state_hash':'manifest_sha256'}[problem]
        state[key] = True if problem == 'state_schema' else 'changed'; write(sp, state)
    elif problem == 'duplicate': bp.write_text('{"schema_version":1,"schema_version":1}')
    elif problem == 'owner': write(op, {'environment_id':'not yours'})
    elif problem == 'owner_symlink': op.unlink(); symlink_or_simulate_guard(op,sp,monkeypatch)
    elif problem == 'source': (root / 'setup.py').write_text('changed software')
    elif problem == 'script_source':
        p = root / 'scripts/client_demo/changed.py'; p.parent.mkdir(parents=True); p.write_text('changed setup code')
    elif problem.startswith('assets_'):
        state['assets'] = {'assets_escape':'../outside','assets_absolute':str(assets),'assets_type':None}[problem]; write(sp, state)
    elif problem == 'route_changed': (assets / 'handover/routes.json').write_text('[]')
    elif problem == 'route_symlink':
        p = assets / 'handover/routes.json'; p.unlink(); symlink_or_simulate_guard(p,sp,monkeypatch)
    elif problem == 'record_list': write(bp, [])
    elif problem == 'record_large': bp.write_text('x' * 65537)
    elif problem == 'record_invalid': bp.write_text('{')
    elif problem == 'moved':
        new = root.with_name('Moved'); root.rename(new); env = new / '.venv-client'
    with pytest.raises(ValueError, match=expected):
        local_setup.managed_routes(env)


def test_unmanaged_install_remains_explicit_and_does_not_read_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / '.pansegai-client.json').write_text('not an install')
    assert local_setup.managed_routes(tmp_path / 'unmanaged') is None
    with pytest.raises(ValueError, match='binding is missing'):
        local_setup.managed_routes(tmp_path / '.venv-client')


@pytest.mark.parametrize('tokens', [[], ['--config=ROUTE'], ['--config','ROUTE'], ['--device=cpu'], ['--device','cpu']])
def test_managed_options_bind_cpu_without_shell_or_extra_user_arguments(tmp_path, tokens):
    route = tmp_path / 'folder with spaces/routes.json'
    tokens = [str(route) if t == 'ROUTE' else t.replace('=ROUTE', '=' + str(route)) for t in tokens]
    result = entrypoint.bind_arguments(['scan.nii.gz', '--out', 'new result', *tokens], route, {})
    assert result[:3] == ['scan.nii.gz','--out','new result']
    assert str(route) in result or '--config=' + str(route) in result
    assert 'cpu' in result or '--device=cpu' in result


@pytest.mark.parametrize('tokens,environment,reason', [
    (['--config','other'], {}, 'Configuration conflicts'),
    (['--config=other'], {}, 'Configuration conflicts'),
    (['--config','ROUTE','--config','ROUTE'], {}, 'Configuration conflicts'),
    ([], {'PANSEGAI_ROUTES_CONFIG':'other'}, 'Configuration conflicts'),
    (['--config'], {}, '--config requires'), (['--device'], {}, '--device requires'),
    (['--device=cuda'], {}, 'requires CPU'), (['--device','auto'], {}, 'requires CPU'),
    (['--device','cpu','--device','cpu'], {}, 'requires CPU'),
    (['--overwrite'], {}, 'no overwrite')])
def test_managed_conflicts_are_precise_and_fail_closed(tmp_path, tokens, environment, reason):
    route = tmp_path / 'routes.json'
    with pytest.raises(ValueError, match=reason):
        entrypoint.bind_arguments([str(route) if t == 'ROUTE' else t for t in tokens], route, environment)


def test_matching_environment_config_is_not_an_override(tmp_path):
    route = tmp_path / 'routes.json'
    assert entrypoint.bind_arguments(['scan.nii'], route, {'PANSEGAI_ROUTES_CONFIG':str(route)})[-2:] == ['--device','cpu']


@pytest.mark.parametrize('modality', ['CT','MRI_T2'])
def test_exact_command_uses_frozen_route_and_preserves_native_grid(release, tmp_path, monkeypatch, capsys, modality):
    monkeypatch.delenv('PANSEGAI_ROUTES_CONFIG', raising=False)
    monkeypatch.setenv('PANSEGAI_OFFLINE_GUARD_ACTIVE', '1')  # Synthetic child; real guard has separate subprocess checks.
    monkeypatch.setattr(entrypoint, 'managed_routes', lambda: release)
    offline = []; monkeypatch.setattr(entrypoint,'enable_offline', lambda root: offline.append(root))
    scan = tmp_path / 'a scan.nii.gz'
    affine = np.diag([.8,1.2,2.,1.]); data = np.arange(120, dtype=np.float32).reshape(4,5,6)
    image = nib.Nifti1Image(data,affine); image.header.set_xyzt_units('mm'); nib.save(image,scan)
    write(tmp_path / 'a scan.json', {'schema_version':1,'modality':modality,'input_sha256':hashlib.sha256(scan.read_bytes()).hexdigest()})
    calls = []
    def predict(self, image, *, device):
        contract,_,_ = frozen.load_binding(self.bundle_root)
        calls.append((contract['modality'], contract['fold'],device))
        return BackendResult(nib.Nifti1Image((data>60).astype(np.uint8),image.affine,image.header),
            {'checkpoint_sha256':contract['checkpoint_final_sha256']}, frozenset({0,1}))
    monkeypatch.setattr(frozen.FrozenBackend,'predict',predict)
    out = tmp_path / 'new output'
    assert entrypoint.main([str(scan),'--out',str(out)]) == 0
    assert calls == [(modality,0 if modality == 'CT' else 1,'cpu')] and len(offline) == 1
    mask = nib.load(out / 'a scan_pancreas.nii.gz')
    np.testing.assert_array_equal(np.asanyarray(mask.dataobj), data>60)
    np.testing.assert_array_equal(mask.affine,nib.load(scan).affine)
    assert mask.shape == image.shape and mask.header.get_zooms() == image.header.get_zooms()
    record = json.loads((out / 'a scan_pancreas.json').read_text())
    assert record['modality'] == modality and record['routing']['config_path'] == str(release)
    assert record['routing']['disable_tta'] is False
    assert record['modality_declaration']['sequence_authenticity_verified'] is False
    assert record['prediction_measurements']['prediction_volume_ml'] == pytest.approx(np.count_nonzero(data>60)*.8*1.2*2/1000)
    assert (out / 'a scan_report/index.html').is_file()
    receipt = json.loads((out / 'run-receipt.json').read_text())
    assert receipt['schema_version'] == 1 and receipt['status'] == 'SUCCESS' and receipt['interface'] == 'direct'
    assert receipt['evidence']['mask_sha256'] == record['output']['sha256']
    import csv
    with (out / 'run_registry.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]['checkpoint_sha256'] == receipt['checkpoint_sha256']
    assert entrypoint.main([str(scan),'--out',str(out)]) == 2
    assert len(calls) == 1 and json.loads((out / 'run-receipt.json').read_text()) == receipt
    assert 'Runtime through mask/metadata:' in capsys.readouterr().out


@pytest.mark.parametrize('failure', ['missing_metadata', 'wrong_hash', 'unsupported', 'recipe', 'model_changed'])
def test_exact_command_never_predicts_on_unsafe_inputs(release,tmp_path,monkeypatch,capsys,failure):
    monkeypatch.delenv('PANSEGAI_ROUTES_CONFIG', raising=False)
    monkeypatch.setattr(entrypoint,'managed_routes',lambda:release)
    monkeypatch.setattr(entrypoint,'enable_offline',lambda root:None)
    monkeypatch.setattr(frozen.FrozenBackend,'predict',lambda *a,**k:pytest.fail('Unsafe command reached predictor'))
    scan = tmp_path / 'scan.nii.gz'; image=nib.Nifti1Image(np.arange(60,dtype=np.float32).reshape(3,4,5),np.eye(4));image.header.set_xyzt_units('mm');nib.save(image,scan)
    record = {'schema_version':1,'modality':'MRI_T2','input_sha256':hashlib.sha256(scan.read_bytes()).hexdigest()}
    reason = {'missing_metadata':'Modality is uncertain','wrong_hash':'SHA-256 does not match',
              'unsupported':'Input metadata requires','recipe':'conflicts','model_changed':'missing or changed'}[failure]
    if failure == 'wrong_hash': record['input_sha256'] = 'a'*64
    if failure == 'unsupported': record['modality'] = 'MRI_T1'
    if failure != 'missing_metadata': write(tmp_path/'scan.json',record)
    if failure == 'model_changed': (tmp_path/'MRI_T2/project_model/fold_1/checkpoint_final.pth').write_bytes(b'corrupted')
    out = tmp_path / 'result'
    assert entrypoint.main([str(scan),'--out',str(out),*(['--disable-tta'] if failure == 'recipe' else [])]) == 2
    assert not list(out.glob('*pancreas.nii.gz')) and reason in capsys.readouterr().err


def test_binding_error_returns_clear_status_without_importing_predictor(monkeypatch,capsys):
    def fail(): raise ValueError('Managed setup is incomplete')
    monkeypatch.setattr(entrypoint,'managed_routes',fail)
    assert entrypoint.main(['scan.nii','--out','unused']) == 2
    assert 'error: Managed setup is incomplete' in capsys.readouterr().err


@pytest.mark.parametrize('cancel',[False,True])
def test_direct_false_success_and_cancellation_are_failed_records(release,tmp_path,monkeypatch,cancel):
    import pansegai.cli.main as cli
    monkeypatch.delenv('PANSEGAI_ROUTES_CONFIG',raising=False)
    monkeypatch.setattr(entrypoint,'managed_routes',lambda:release)
    monkeypatch.setattr(entrypoint,'enable_offline',lambda root:None)
    scan=tmp_path/'scan.nii.gz';image=nib.Nifti1Image(np.arange(60,dtype=np.float32).reshape(3,4,5),np.eye(4));image.header.set_xyzt_units('mm');nib.save(image,scan)
    write(tmp_path/'scan.json',{'schema_version':1,'modality':'MRI_T2','input_sha256':hashlib.sha256(scan.read_bytes()).hexdigest()})
    out=tmp_path/'failed'
    def incomplete(argv):
        out.mkdir()
        if cancel:raise KeyboardInterrupt
        return 0
    monkeypatch.setattr(cli,'main',incomplete)
    assert entrypoint.main([str(scan),'--out',str(out)])==(130 if cancel else 1)
    record=json.loads((out/'run-receipt.json').read_text())
    assert record['status']=='FAILED' and record['exit_code']==(130 if cancel else 1)
    assert not list(out.glob('*pancreas.nii.gz'))


def test_managed_mask_only_output_does_not_bypass_evidence(release,tmp_path,monkeypatch,capsys):
    monkeypatch.delenv('PANSEGAI_ROUTES_CONFIG',raising=False)
    monkeypatch.setattr(entrypoint,'managed_routes',lambda:release)
    monkeypatch.setattr(entrypoint,'enable_offline',lambda root:None)
    assert entrypoint.main(['scan.nii.gz','--output',str(tmp_path/'mask.nii.gz')])==2
    assert 'managed client uses --out' in capsys.readouterr().err and not (tmp_path/'mask.nii.gz').exists()


def test_help_and_unmanaged_commands_keep_original_interface(monkeypatch):
    import pansegai.cli.main as cli
    calls = []; monkeypatch.setattr(cli,'main',lambda argv:calls.append(argv) or 0)
    monkeypatch.setattr(entrypoint,'managed_routes',lambda:None)
    assert entrypoint.main(['scan.nii.gz','--out','out']) == 0
    assert entrypoint.main(['models']) == 0
    assert calls == [['scan.nii.gz','--out','out'],['models']]


def test_real_console_offline_hook_blocks_network_and_propagates_to_workers(tmp_path):
    script = '''
from pathlib import Path
from pansegai.cli.entrypoint import enable_offline
import os, socket, subprocess, sys
os.environ['PANSEGAI_OFFLINE_GUARD_ACTIVE']='1'  # A stale flag must not disable protection.
enable_offline(Path(sys.argv[1]))
enable_offline(Path(sys.argv[1]))  # cached-import path
try: socket.getaddrinfo('example.invalid',443)
except PermissionError as e: assert 'network access is disabled' in str(e)
else: raise AssertionError('parent DNS allowed')
child=subprocess.run([sys.executable,'-c',"import socket; socket.getaddrinfo('example.invalid',443)"],capture_output=True,text=True)
assert child.returncode != 0 and 'network access is disabled' in child.stderr
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path(os.environ['MPLCONFIGDIR']).parts[-2:] == ('.cache', 'matplotlib')
print('OFFLINE_PARENT_AND_WORKER_PASS')
'''
    env = os.environ.copy(); env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2]/'src')
    child = subprocess.run([sys.executable,'-c',script,str(tmp_path)],env=env,capture_output=True,text=True)
    assert child.returncode == 0, child.stderr
    assert 'OFFLINE_PARENT_AND_WORKER_PASS' in child.stdout


def test_setup_shell_and_later_terminal_reuse_owned_setup(managed,monkeypatch):
    root, _, _ = managed; calls=[]
    monkeypatch.setattr(start,'open_terminal',lambda root:calls.append(root) or 0)
    assert start.main(['setup','--shell']) == 0
    assert start.main(['terminal']) == 0 and calls == [root,root]
    with pytest.raises(SystemExit) as exc: start.main(['check','--shell'])
    assert exc.value.code == 2


@pytest.mark.parametrize('windows',[False,True])
def test_ready_shell_changes_only_child_environment(managed,monkeypatch,windows):
    root, _, _ = managed; calls=[]
    # Compute concrete paths before mocking os.name, which also affects pathlib.
    python = start.client_python(root)
    monkeypatch.setattr(start,'client_python',lambda root:python)
    monkeypatch.setenv('PYTHONPATH','stale'); monkeypatch.setenv('PANSEGAI_ROUTES_CONFIG','stale')
    monkeypatch.setattr(start.sys,'platform','win32' if windows else 'linux')
    monkeypatch.setattr(start.subprocess,'run',lambda argv,**kw:calls.append((argv,kw)) or SimpleNamespace(returncode=0))
    assert start.open_terminal(root) == 0
    argv,kw = calls[0]
    assert kw['env']['PATH'].split(os.pathsep)[0] == str(python.parent)
    assert 'PYTHONPATH' not in kw['env'] and 'PANSEGAI_ROUTES_CONFIG' not in kw['env']
    assert os.environ['PYTHONPATH']=='stale' and kw['cwd']==root and 'shell' not in kw
    assert argv[-2:] == ['/D','/K'] if windows else argv == ['/bin/bash','--noprofile','--norc','-i']
