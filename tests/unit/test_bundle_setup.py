"""Automatic setup must preserve trust and reject hostile/ambiguous carriers."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import stat
import zipfile

import pytest

from scripts.client_demo import bundle_setup as bundle


@pytest.fixture
def pin(tmp_path):
    files = {'handover/routes.json': b'{}', 'handover/model/checkpoint.bin': b'synthetic weights'}
    path = tmp_path / 'pin.json'
    path.write_text(json.dumps({'schema_version': 1, 'asset_version': 'client-assets-fixture',
        'files': {n: {'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()} for n, v in files.items()}}))
    return path, files


def archive(path, files, *, prefix='downloaded bundle/'):
    with zipfile.ZipFile(path, 'w') as z:
        for name, data in files.items():
            z.writestr(prefix + name, data)
        z.writestr(prefix + 'source/do_not_execute.py', 'raise RuntimeError("NEVER RUN CARRIER SOURCE")')
    return path


def test_renamed_zip_is_discovered_extracted_verified_and_old_code_ignored(tmp_path, pin):
    manifest, files = pin
    source = archive(tmp_path / 'Client model (1).zip', files)
    assert bundle.discover(tmp_path, manifest) == ('archive', source)
    destination = tmp_path / 'assets/reusable'
    original = source.read_bytes()
    result = bundle.unpack_bundle(source, destination, manifest, reserve_bytes=0)
    assert result['files_checked'] == 2 and result['status'] == 'ASSET_INTEGRITY_PASS'
    assert source.read_bytes() == original
    assert not (destination / 'source').exists()
    for name, data in files.items():
        assert (destination / name).read_bytes() == data
    assert bundle.discover(tmp_path, manifest) == ('directory', destination.resolve())


@pytest.mark.parametrize('name', ['../escape', '/absolute', 'C:/outside', 'a/../b', 'a\\b',
    'a//b', 'a/./b', '.', 'bad\x00name', 'a:b', 'bad\nname'])
def test_unsafe_names_reject(name):
    with pytest.raises(ValueError, match='Unsafe bundle member'):
        bundle.safe_name(name)


@pytest.mark.parametrize('kind,message', [('missing','missing a pinned asset'), ('size','changed size'),
    ('hash','checksum mismatch'), ('duplicate','Duplicate/case-colliding'), ('symlink','Links, special files'),
    ('traversal','Unsafe bundle member'), ('two-roots','exactly one handover')])
def test_bad_carrier_never_publishes_partial_assets(tmp_path, pin, kind, message):
    manifest, files = pin
    bad = dict(files)
    if kind == 'missing': bad.pop('handover/model/checkpoint.bin')
    elif kind == 'size': bad['handover/model/checkpoint.bin'] = b'short'
    elif kind == 'hash': bad['handover/model/checkpoint.bin'] = b'X' * len(bad['handover/model/checkpoint.bin'])
    source = archive(tmp_path / 'bundle.zip', bad)
    with zipfile.ZipFile(source, 'a') as z:
        if kind == 'duplicate': z.writestr('downloaded bundle/HANDOVER/routes.json', '{}')
        elif kind == 'symlink':
            info = zipfile.ZipInfo('link'); info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, '../outside')
        elif kind == 'traversal': z.writestr('../escape', b'bad')
        elif kind == 'two-roots': z.writestr('other/handover/routes.json', '{}')
    destination = tmp_path / 'assets/pinned'
    with pytest.raises(ValueError, match=message):
        bundle.unpack_bundle(source, destination, manifest, reserve_bytes=0)
    assert not destination.exists()
    assert not list(destination.parent.glob('.pansegai-extract-*'))
    assert not (tmp_path / 'escape').exists()


def test_no_space_and_existing_destination_preserve_originals(tmp_path, pin, monkeypatch):
    manifest, files = pin
    source = archive(tmp_path / 'bundle.zip', files)
    destination = tmp_path / 'assets/pinned'
    monkeypatch.setattr(bundle.shutil, 'disk_usage', lambda p: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match='Not enough free space'):
        bundle.unpack_bundle(source, destination, manifest)
    assert not destination.exists()
    destination.mkdir(); (destination / 'keep').write_bytes(b'original')
    with pytest.raises(ValueError, match='not be overwritten'):
        bundle.unpack_bundle(source, destination, manifest)
    assert (destination / 'keep').read_bytes() == b'original'


def test_ambiguous_carriers_and_missing_bundle_require_clear_choice(tmp_path, pin):
    manifest, files = pin
    with pytest.raises(ValueError, match='Put ONE supplied model-bundle'):
        bundle.discover(tmp_path, manifest)
    one = archive(tmp_path / 'one.zip', files)
    archive(tmp_path / 'two.zip', files)
    with pytest.raises(ValueError, match='Put ONE'):
        bundle.discover(tmp_path, manifest)
    assert bundle.discover(tmp_path, manifest, one) == ('archive', one.resolve())


def test_outside_explicit_bundle_is_not_read(tmp_path, pin):
    manifest, _ = pin
    root = tmp_path / 'software'; root.mkdir()
    with pytest.raises(ValueError, match='inside this software folder'):
        bundle.discover(root, manifest, tmp_path / 'outside.zip')


@pytest.mark.parametrize('value', [[], {}, {'schema_version': 1, 'files': []},
    {'schema_version': 1, 'files': {'handover/routes.json': {'bytes': True, 'sha256': 'a' * 64}}},
    {'schema_version': 1, 'files': {'handover/routes.json': {'bytes': 1, 'sha256': 'wrong'}}}])
def test_malformed_pin_rejects(tmp_path, value):
    path = tmp_path / 'pin.json'; path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='manifest|size|hash'):
        bundle.read_pin(path)
