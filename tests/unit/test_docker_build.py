"""Public build isolation never copies credentials or weakens remote TLS."""
import json
from types import SimpleNamespace

import pytest

from scripts.client_demo import docker_build as docker


@pytest.mark.parametrize('endpoint', ['tcp://remote:2376', 'ssh://remote', ''])
def test_remote_or_unknown_daemons_rejected(endpoint, monkeypatch):
    monkeypatch.setattr(docker.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=endpoint))
    with pytest.raises(ValueError, match='local Docker'):
        docker.local_endpoint({'DOCKER_HOST': endpoint})


def test_public_build_isolated_config_plugin_discovery_and_no_credentials(tmp_path, monkeypatch):
    (tmp_path / 'Dockerfile').write_text('FROM scratch')
    (tmp_path / '.dockerignore').write_text('**')
    monkeypatch.setenv('DOCKER_HOST', 'unix:///synthetic/docker.sock')
    monkeypatch.setenv('DOCKER_CONTEXT', 'must-not-override-selected-endpoint')
    seen = []
    def run(argv, **kwargs):
        path = docker.Path(argv[2]); value = json.loads((path / 'config.json').read_text())
        assert set(value) == {'auths', 'cliPluginsExtraDirs'} and value['auths'] == {}
        assert argv[3:5] == ['--host', 'unix:///synthetic/docker.sock']
        assert kwargs['env']['DOCKER_BUILDKIT'] == '1' and 'DOCKER_CONTEXT' not in kwargs['env']
        assert kwargs['timeout'] == 42
        seen.append(path)
    monkeypatch.setattr(docker.subprocess, 'run', run)
    docker.public_build(tmp_path, 'pansegai-qa:fixture', timeout=42)
    assert len(seen) == 1 and not seen[0].exists()


def test_bad_context_and_tag_reject_before_docker(tmp_path, monkeypatch):
    monkeypatch.setattr(docker.subprocess, 'run', lambda *a, **k: pytest.fail('invalid request reached Docker'))
    with pytest.raises(ValueError, match='local pansegai-qa'):
        docker.public_build(tmp_path, 'private.registry/image')
    with pytest.raises(ValueError, match='allowlisted'):
        docker.public_build(tmp_path, 'pansegai-qa:fixture')


def test_local_context_lookup_is_bounded_and_does_not_query_auth(monkeypatch):
    calls = []
    def run(argv, **kw):
        calls.append((argv, kw)); return SimpleNamespace(stdout='unix:///local/socket\n')
    monkeypatch.setattr(docker.subprocess, 'run', run)
    assert docker.local_endpoint({}) == 'unix:///local/socket'
    assert calls[0][0] == ['docker', 'context', 'inspect', '--format', '{{.Endpoints.docker.Host}}']
    assert calls[0][1]['timeout'] == 15


def test_docker_cli_propagates_build_error_and_rejects_bad_timeout(monkeypatch):
    calls = []
    monkeypatch.setattr(docker, 'public_build', lambda *a, **kw: calls.append((a, kw)))
    assert docker.main(['--tag', 'pansegai-qa:fixture', '--timeout', '42']) == 0
    assert calls[0][1]['timeout'] == 42
    with pytest.raises(SystemExit) as exc:
        docker.main(['--tag', 'pansegai-qa:fixture', '--timeout', '0'])
    assert exc.value.code == 2
    def fail(*a, **kw): raise ValueError('synthetic build failure')
    monkeypatch.setattr(docker, 'public_build', fail)
    with pytest.raises(SystemExit) as exc:
        docker.main(['--tag', 'pansegai-qa:fixture'])
    assert exc.value.code == 1
