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
