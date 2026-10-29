"""Windows installs exact bare-version PyPI wheels, never normalises sealed pins."""
import json
from pathlib import Path
import re
import hashlib

import pytest

from scripts.client_demo import setup_client as setup


@pytest.mark.parametrize('platform', ['win32', 'darwin', 'linux'])
def test_package_index_selection_and_safe_child_environment(tmp_path, monkeypatch, platform):
    monkeypatch.delenv('MPLCONFIGDIR', raising=False)
    calls = []
    monkeypatch.setattr(setup.sys, 'platform', platform)
    monkeypatch.setenv('PANSEGAI_OFFLINE', '1')
    monkeypatch.setenv('PYTHONPATH', 'old-offline-hook')
    def run(command, **kw):
        assert 'PANSEGAI_OFFLINE' not in kw['env'] and 'PYTHONPATH' not in kw['env']
        assert kw['env']['MPLCONFIGDIR'] == str(tmp_path/'.cache/matplotlib')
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


def test_good_offline_cache_uses_verified_local_wheels_and_comparator_lock(tmp_path, monkeypatch):
    cache = tmp_path/'cache'; cache.mkdir(); (cache/'fixture.whl').write_bytes(b'wheel')
    (cache/'wheelhouse.json').write_text(json.dumps({'files': {'fixture.whl': hashlib.sha256(b'wheel').hexdigest()}}))
    calls = []; monkeypatch.setattr(setup.subprocess, 'run', lambda command, **kw: calls.append(command))
    setup.install_packages(tmp_path, Path('python'), cache, comparators=True)
    assert calls[0][3:6] == ['install', '--no-index', '--find-links']
    assert any('client-cpu-totalseg.txt' in str(a) for c in calls for a in c)


@pytest.mark.parametrize('failure', [None, 'python', 'existing', 'cache'])
def test_manual_setup_cli_preserves_safety_contract(tmp_path, monkeypatch, failure):
    environment = tmp_path/'env'; cache = tmp_path/'cache'; cache.mkdir()
    (cache/'fixture.whl').write_bytes(b'wheel')
    digest = '0' * 64 if failure == 'cache' else hashlib.sha256(b'wheel').hexdigest()
    (cache/'wheelhouse.json').write_text(json.dumps({'files': {'fixture.whl': digest}}))
    monkeypatch.setattr(setup.sys, 'argv', ['setup_client.py','--venv',str(environment),'--wheelhouse',str(cache)])
    if failure == 'python': monkeypatch.setattr(setup.sys, 'version_info', (3, 12))
    if failure == 'existing': environment.mkdir(); (environment/'keep').write_bytes(b'original')
    created, installed = [], []
    monkeypatch.setattr(setup.venv.EnvBuilder, 'create', lambda self, path: created.append(path))
    monkeypatch.setattr(setup, 'install_packages', lambda *a: installed.append(a))
    if failure:
        with pytest.raises(SystemExit) as exc: setup.main()
        assert exc.value.code == 2 and not created and not installed
        if failure == 'existing': assert (environment/'keep').read_bytes() == b'original'
    else:
        setup.main()
        assert created == [environment.resolve()] and len(installed) == 1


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
