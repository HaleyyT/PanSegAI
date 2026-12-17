"""A separately opened verifier must find only the pinned bootstrap Node."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib.util
import json
import os
import pytest


def module():
    path = Path(__file__).resolve().parents[2] / 'scripts/client_demo/verify_windows_build.py'
    spec = importlib.util.spec_from_file_location('windows_verifier_under_test', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def bootstrap(tmp_path, monkeypatch):
    app = module()
    node = tmp_path / 'private-node/node.exe'
    node.parent.mkdir()
    node.write_bytes(b'isolated runtime fixture; never executed')
    digest = hashlib.sha256(node.read_bytes()).hexdigest()
    monkeypatch.setattr(app, 'NODE_SHA256', digest)
    (tmp_path / '.pansegai-bootstrap.json').write_text(json.dumps({'node': {
        'ready': True, 'executable': str(node), 'executable_sha256': digest}}), encoding='utf-8-sig')
    return app, node


def test_separate_verifier_restores_private_node_without_global_path_change(tmp_path, monkeypatch):
    app, node = bootstrap(tmp_path, monkeypatch)
    monkeypatch.setenv('PATH', str(tmp_path / 'no-global-node'))
    monkeypatch.setenv('PYTHONPATH', 'another-checkout')
    before = dict(os.environ)
    probes = []
    def probe(args, **kwargs):
        probes.append((args, kwargs['env']))
        return SimpleNamespace(returncode=0, stdout='v24.22.1\n' if args[1] == '--version' else 'x64\n')
    monkeypatch.setattr(app.subprocess, 'run', probe)
    env = app.verification_environment(tmp_path)
    assert dict(os.environ) == before
    assert env['PATH'].split(os.pathsep)[0] == str(node.parent)
    assert 'PYTHONPATH' not in env
    assert len(probes) == 2 and all(args[0] == str(node) for args, _ in probes)
    assert all(e['PATH'] == env['PATH'] for _, e in probes)


def test_changed_private_node_is_refused_before_execution(tmp_path, monkeypatch):
    app, node = bootstrap(tmp_path, monkeypatch)
    node.write_bytes(b'changed runtime')
    monkeypatch.setattr(app.subprocess, 'run', lambda *a, **k: pytest.fail('Changed runtime executed'))
    with pytest.raises(ValueError, match='SHA256'):
        app.verification_environment(tmp_path)
