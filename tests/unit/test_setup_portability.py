"""Windows installs exact bare-version PyPI wheels, never normalises sealed pins."""
import json
from pathlib import Path
import re

import pytest

from scripts.client_demo import setup_client as setup


@pytest.mark.parametrize('platform', ['win32', 'darwin', 'linux'])
def test_package_index_selection_and_safe_child_environment(tmp_path, monkeypatch, platform):
    calls = []
    monkeypatch.setattr(setup.sys, 'platform', platform)
    monkeypatch.setenv('PANSEGAI_OFFLINE', '1')
    monkeypatch.setenv('PYTHONPATH', 'old-offline-hook')
    def run(command, **kw):
        assert 'PANSEGAI_OFFLINE' not in kw['env'] and 'PYTHONPATH' not in kw['env']
        assert kw.get('check') is True
        calls.append(command)
    monkeypatch.setattr(setup.subprocess, 'run', run)
    setup.install_packages(tmp_path, tmp_path / '.venv-client/Scripts/python.exe')
    if platform == 'linux':
        assert '--index-url' in calls[0] and 'https://download.pytorch.org/whl/cpu' in calls[0]
    else:
        assert not any('--index-url' in c or '--extra-index-url' in c for c in calls)
    assert any('client-cpu.txt' in str(a) for c in calls for a in c)
    assert any('--no-deps' in c and '--no-build-isolation' in c for c in calls)


def test_changed_offline_wheel_rejects_before_installer(tmp_path, monkeypatch):
    cache = tmp_path / 'cache'; cache.mkdir()
    (cache / 'wheelhouse.json').write_text(json.dumps({'files': {'changed.whl': '0' * 64}}))
    (cache / 'changed.whl').write_bytes(b'changed')
    monkeypatch.setattr(setup.subprocess, 'run', lambda *a, **k: pytest.fail('Corrupt wheel reached installer'))
    with pytest.raises(ValueError, match='Offline wheel hash mismatch'):
        setup.install_packages(tmp_path, Path('python'), cache)


def test_readme_and_os_guides_use_shared_entry_and_resolve_local_links():
    root = Path(__file__).resolve().parents[2]
    readme = (root / 'README.md').read_text()
    for os_name, command in [('windows', 'py -3.11'), ('macos', 'python3.11'), ('linux', 'python3.11')]:
        path = root / f'docs/deployment/client/{os_name}.md'
        assert f'docs/deployment/client/{os_name}.md' in readme
        text = path.read_text()
        for action in ['setup', 'check', 'test']:
            assert f'{command} start.py {action}' in text
        for link in re.findall(r'\]\(([^)]+)\)', text):
            if not link.startswith(('https:', '#')):
                assert (path.parent / link).resolve().is_file(), link
