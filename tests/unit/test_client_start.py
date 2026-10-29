"""Copy/paste setup and reruns without private data or dependency installs."""
import hashlib
import json
import subprocess
from types import SimpleNamespace

import pytest

from scripts.client_demo import client_start as start


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / 'Software with spaces'; root.mkdir()
    for name in ['pyproject.toml', 'setup.py']:
        (root / name).write_text('# synthetic source')
    pin = root / 'releases/assets/client-assets-20261028.1.json'; pin.parent.mkdir(parents=True)
    assets = root / 'Model bundle'; (assets / 'handover').mkdir(parents=True)
    (assets / 'handover/routes.json').write_bytes(b'{}')
    pin.write_text(json.dumps({'schema_version': 1, 'asset_version': 'fixture',
        'files': {'handover/routes.json': {'bytes': 2, 'sha256': hashlib.sha256(b'{}').hexdigest()}}}))
    monkeypatch.setattr(start, 'ROOT', root)
    calls = []
    def create(self, environment):
        python = start.client_python(root); python.parent.mkdir(parents=True, exist_ok=True); python.write_bytes(b'fixture interpreter')
    monkeypatch.setattr(start.venv.EnvBuilder, 'create', create)
    monkeypatch.setattr(start, 'install_packages', lambda *a, **kw: calls.append(('install', a)))
    monkeypatch.setattr(start, 'command', lambda argv, root, **kw: calls.append(('command', list(map(str, argv)), kw)))
    return root, assets, calls


def test_setup_run_check_test_and_safe_idempotent_setup(project):
    root, assets, calls = project
    assert start.main(['setup']) == 0
    state = json.loads((root / start.STATE).read_text())
    assert state['phase'] == 'READY' and state['assets'] == 'Model bundle' and state['qa_tools']
    assert not (root / '.pansegai-setup.lock').exists()
    assert len([c for c in calls if c[0] == 'install']) == 1
    assert start.main(['setup']) == 0
    assert len([c for c in calls if c[0] == 'install']) == 1
    assert start.main([]) == start.main(['check']) == start.main(['test', '--docker']) == 0
    run = next(c for c in calls if c[0] == 'command' and 'client-studio' in c[1])
    assert run[1][-1] == str(assets / 'handover/routes.json') and run[2]['offline'] is True
    assert calls[-1][1][-2:] == ['--mutations', '--docker']
    assert calls[-1][1][2:4] == ['--assets-dir', str(assets)]


def test_unmanaged_venv_is_never_adopted(project):
    root, _, calls = project
    environment = root / '.venv-client'; environment.mkdir(); (environment / 'keep').write_bytes(b'user data')
    assert start.main(['setup']) == 2
    assert not calls and (environment / 'keep').read_bytes() == b'user data'


def test_failed_owned_install_can_resume_without_manual_cleanup(project, monkeypatch):
    root, _, _ = project
    def fail(*a, **k): raise subprocess.CalledProcessError(1, ['synthetic pip'])
    monkeypatch.setattr(start, 'install_packages', fail)
    assert start.main(['setup']) == 1
    assert json.loads((root / start.STATE).read_text())['phase'] == 'INSTALLING'
    monkeypatch.setattr(start, 'install_packages', lambda *a, **k: None)
    assert start.main(['setup']) == 0
    assert json.loads((root / start.STATE).read_text())['phase'] == 'READY'


def test_changed_input_bundle_or_state_cannot_be_ready(project):
    root, assets, _ = project
    assert start.main(['setup']) == 0
    (assets / 'handover/routes.json').write_bytes(b'[]')
    assert start.main(['check']) == 2
    assert start.main(['setup']) == 2
    state = json.loads((root / start.STATE).read_text()); state['assets'] = '../outside'
    (root / start.STATE).write_text(json.dumps(state))
    assert start.main([]) == 2


def test_runtime_only_setup_does_not_claim_qa_readiness(project):
    root, _, calls = project
    assert start.main(['setup', '--without-qa']) == 0
    assert start.main(['test']) == 2
    assert not any('requirements/client-qa.txt' in ' '.join(c[1]) for c in calls if c[0] == 'command')


def test_lock_rejects_concurrent_setup_without_removing_other_lock(project):
    root, _, calls = project
    lock = root / '.pansegai-setup.lock'; lock.write_text('other setup')
    assert start.main(['setup']) == 2
    assert lock.read_text() == 'other setup' and not calls


def test_source_change_requires_setup_and_reinstalls_only_owned_environment(project):
    root, _, calls = project
    assert start.main(['setup']) == 0
    (root / 'setup.py').write_text('# changed source')
    assert start.main([]) == 2
    assert start.main(['setup']) == 0
    assert len([c for c in calls if c[0] == 'install']) == 2


def test_changed_owner_blocks_ready_environment_reuse_and_execution(project):
    root, _, calls = project
    assert start.main(['setup']) == 0
    (root / '.venv-client/.pansegai-owner.json').write_text('{"environment_id":"different"}')
    calls.clear()
    assert start.main([]) == start.main(['setup']) == 2
    assert not calls


def test_wrong_python_and_missing_setup_fail_before_commands(project, monkeypatch):
    _, _, calls = project
    assert start.main([]) == 2
    monkeypatch.setattr(start.sys, 'version_info', (3, 12))
    assert start.main(['setup']) == 2
    assert not calls


def test_child_failure_and_cancellation_propagate(project, monkeypatch):
    assert start.main(['setup']) == 0
    def fail(*a, **k): raise subprocess.CalledProcessError(7, ['fixture'])
    monkeypatch.setattr(start, 'command', fail)
    assert start.main([]) == 7
    def cancel(*a, **k): raise KeyboardInterrupt
    monkeypatch.setattr(start, 'command', cancel)
    assert start.main([]) == 130


def test_offline_cache_unavailable_rejects_without_creating_env(project, monkeypatch):
    root, _, _ = project
    monkeypatch.setattr(start.sys, 'platform', 'linux')
    assert start.main(['setup', '--offline']) == 2
    assert not (root / '.venv-client').exists()


def test_windows_arm_and_32_bit_python_reject_before_extraction(project, monkeypatch):
    root, _, calls = project
    monkeypatch.setattr(start.sys, 'platform', 'win32')
    monkeypatch.setattr(start.platform, 'machine', lambda: 'ARM64')
    assert start.main(['setup']) == 2
    monkeypatch.setattr(start.platform, 'machine', lambda: 'AMD64')
    monkeypatch.setattr(start.sys, 'maxsize', 2**31 - 1)
    assert start.main(['setup']) == 2
    assert not calls and not (root / start.STATE).exists()
