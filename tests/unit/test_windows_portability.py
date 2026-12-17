"""Regression checks for observed standard-user Windows ZIP failures."""
from pathlib import Path
from types import SimpleNamespace
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts'))
import appearance_augmentation_runtime as appearance
from pansegai.data import mri_nnunet_preprocessing as preprocessing
from pansegai.cli.windows_evidence import safe_member


def test_windows_unprivileged_directory_staging_preserves_source(tmp_path, monkeypatch):
    source, destination = tmp_path/'source', tmp_path/'private-copy'
    (source/'nested').mkdir(parents=True)
    (source/'nested/data.bin').write_bytes(b'immutable-input')
    def denied(*args, **kwargs):
        error = OSError('A required privilege is not held by the client')
        error.winerror = 1314
        raise error
    monkeypatch.setattr(Path, 'symlink_to', denied)
    monkeypatch.setattr(appearance, 'os', SimpleNamespace(name='nt'))
    appearance.stage_directory(source, destination)
    assert not destination.is_symlink()
    assert (destination/'nested/data.bin').read_bytes() == b'immutable-input'
    (destination/'nested/data.bin').write_bytes(b'private-change')
    assert (source/'nested/data.bin').read_bytes() == b'immutable-input'


def test_directory_staging_does_not_hide_other_io_errors(tmp_path, monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError('Destination is not writable')
    monkeypatch.setattr(Path, 'symlink_to', denied)
    monkeypatch.setattr(appearance, 'os', SimpleNamespace(name='nt'))
    with pytest.raises(PermissionError, match='not writable'):
        appearance.stage_directory(tmp_path, tmp_path/'copy')
    assert not (tmp_path/'copy').exists()


def test_zip_preparation_without_git_records_unknown(tmp_path, monkeypatch):
    def absent(*args, **kwargs):
        raise FileNotFoundError('git is absent')
    monkeypatch.setattr(preprocessing.subprocess, 'run', absent)
    assert preprocessing.git_revision(tmp_path) == 'UNKNOWN'


def test_evidence_rejects_raw_filename_before_windows_zip_normalisation():
    assert not safe_member(zipfile.ZipInfo('a\\secret.log'))
    assert not safe_member(zipfile.ZipInfo('summary.json\x00hidden'))
    assert safe_member(zipfile.ZipInfo('qa/pytest.log'))


def test_windows_reference_staging_copies_exact_bytes(tmp_path, monkeypatch):
    runtime = appearance
    source = tmp_path/'references'
    source.mkdir()
    (source/'case.nii.gz').write_bytes(b'exact-reference-container')
    def denied(*args, **kwargs):
        error = OSError('symlink privilege denied')
        error.winerror = 1314
        raise error
    monkeypatch.setattr(Path,'symlink_to',denied)
    monkeypatch.setattr(runtime,'os',SimpleNamespace(name='nt'))
    destination = tmp_path/'working-references'
    runtime.stage_references(source,destination,['case'],'.nii.gz')
    assert (destination/'case.nii.gz').read_bytes() == (source/'case.nii.gz').read_bytes()
    assert not (destination/'case.nii.gz').is_symlink()
