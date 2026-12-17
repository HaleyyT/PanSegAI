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


def test_asset_pin_rejects_traversal_and_symlink_escape(tmp_path, make_directory_alias):
    verify = module('verify_assets').verify_assets
    outside = tmp_path / 'outside'; outside.mkdir(); (outside / 'checkpoint.bin').write_bytes(b'x')
    root = tmp_path / 'assets'; root.mkdir(); make_directory_alias(root / 'escape', outside)
    manifest = tmp_path / 'pin.json'
    for name in ['../outside/checkpoint.bin', 'escape/checkpoint.bin']:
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


@pytest.mark.controlled_assets
def test_curated_package_retains_pinned_regression_support_and_recording_guide():
    package = module('package_software')
    support = package.required_support_files(ROOT)
    assert 'reports/data_audit/msd_task07/case_metadata.csv' in support
    assert 'notebooks/05-02_ct_resolution_robustness_fold2_v1.ipynb' in support
    assert all(package.include_source_path(name, support) for name in support)
    assert package.include_source_path('docs/recording/COMMANDS.txt', support)
    for name in ['docs/deployment/client/windows_teammate_test.md','WINDOWS_TEST_NOTES.txt','src/pansegai/cli/windows_evidence.py']:
        assert (ROOT/name).is_file() and package.include_source_path(name,support)
    for filename in ['README.md','CLIENT_START_HERE.md','docs/deployment/client/windows.md']:
        assert 'windows_teammate_test.md' in (ROOT/filename).read_text()
    assert not package.include_source_path('reports/unrelated-large-archive.json', support)


def test_curated_package_refuses_changed_support_bytes(tmp_path):
    package = module('package_software')
    artifact = tmp_path / 'reports' / 'fixture.json'
    artifact.parent.mkdir(); artifact.write_bytes(b'original')
    manifest = tmp_path / 'tests' / 'release_support_manifest.json'
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({'files': {'reports/fixture.json': hashlib.sha256(b'original').hexdigest()}}))
    assert package.required_support_files(tmp_path) == {'reports/fixture.json'}
    artifact.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed test-support'):
        package.required_support_files(tmp_path)
