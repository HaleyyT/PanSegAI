"""Synthetic asset pinning and independent software/asset-root contracts."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[2]

def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts/client_demo' / (name + '.py'))
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def test_asset_pin_detects_modified_bytes_and_missing_files(tmp_path):
    verify = module('verify_assets').verify_assets
    asset = tmp_path / 'checkpoint.bin'; asset.write_bytes(b'synthetic')
    manifest = tmp_path / 'pin.json'
    manifest.write_text(json.dumps({'schema_version': 1, 'asset_version': 'fixture', 'files': {'checkpoint.bin': {'bytes': 9, 'sha256': hashlib.sha256(b'synthetic').hexdigest()}}}))
    assert verify(tmp_path, manifest)['status'] == 'ASSET_INTEGRITY_PASS'
    asset.write_bytes(b'tampered!')
    with pytest.raises(ValueError, match='checksum mismatch'): verify(tmp_path, manifest)
    asset.unlink()
    with pytest.raises(ValueError, match='Missing or changed'): verify(tmp_path, manifest)


def test_asset_pin_rejects_traversal_and_symlink_escape(tmp_path):
    verify = module('verify_assets').verify_assets
    outside = tmp_path / 'outside'; outside.write_bytes(b'x')
    root = tmp_path / 'assets'; root.mkdir(); (root / 'escape').symlink_to(outside)
    manifest = tmp_path / 'pin.json'
    for name in ['../outside', 'escape']:
        manifest.write_text(json.dumps({'schema_version': 1, 'asset_version': 'fixture', 'files': {name: {'bytes': 1, 'sha256': hashlib.sha256(b'x').hexdigest()}}}))
        with pytest.raises(ValueError, match='Unsafe|escapes'): verify(root, manifest)


def test_current_source_and_models_can_live_in_separate_folders(tmp_path, monkeypatch):
    demo = module('demo_release'); assets = tmp_path / 'private assets'; (assets / 'handover').mkdir(parents=True)
    source = tmp_path / 'new software'; source.mkdir(); (source / 'pyproject.toml').write_text('[project]')
    python = tmp_path / 'python'; python.write_bytes(b'synthetic')
    calls = []
    monkeypatch.setattr(demo.subprocess, 'run', lambda args, **kwargs: calls.append((args, kwargs)) or SimpleNamespace(returncode=0))
    assert demo.main(['check', '--assets-dir', str(assets), '--source', str(source), '--python', str(python)]) == 0
    args, kwargs = calls[0]
    assert args[1] == str(source / 'scripts/client_demo/verify_models.py')
    assert args[3] == str(assets / 'handover')
    assert kwargs['cwd'] == source
    assert kwargs['env']['PANSEGAI_ROUTES_CONFIG'] == str(assets / 'handover/routes.json')
    assert kwargs['env']['PYTHONPATH'] == str(source / 'src/pansegai/runtime_offline')
    assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == ''


def test_legacy_combined_layout_remains_supported(tmp_path, monkeypatch):
    demo = module('demo_release'); (tmp_path / 'source').mkdir(); (tmp_path / 'source/pyproject.toml').write_text('[project]'); (tmp_path / 'handover').mkdir()
    monkeypatch.setattr(demo, '__file__', str(tmp_path / 'CLIENT_DEMO.py'))
    assert demo.main(['check', '--release', str(tmp_path), '--dry-run']) == 0


def test_separate_source_must_exist_before_any_subprocess(tmp_path, monkeypatch):
    demo = module('demo_release'); (tmp_path / 'handover').mkdir()
    monkeypatch.setattr(demo.subprocess, 'run', lambda *a, **k: pytest.fail('Missing source must reject before executing'))
    with pytest.raises(SystemExit) as exc:
        demo.main(['check', '--assets-dir', str(tmp_path), '--source', str(tmp_path / 'missing')])
    assert exc.value.code == 2
