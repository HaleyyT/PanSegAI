"""Package ambiguity must fail before medical images are read or copied."""
import csv

import pytest

from scripts.run_mri_kaggle_smoke import fingerprint_lookup, unique


def write_index(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row():
    return dict(case_id='AHN_0001', image_archive_member='t2/imagesTr/AHN_0001_0000.nii.gz',
                mask_archive_member='t2/labelsTr/AHN_0001.nii.gz',
                image_sha256='a' * 64, mask_sha256='b' * 64)


def test_duplicate_fingerprint_rows_are_rejected(tmp_path):
    index = tmp_path / 'source_fingerprints.csv'
    write_index(index, [row(), row()])
    with pytest.raises(ValueError, match='Duplicate case IDs'):
        fingerprint_lookup(index)


@pytest.mark.parametrize('member', [
    '../outside.nii.gz', '/outside.nii.gz', r'..\outside.nii.gz',
    r'\outside.nii.gz', r'C:\outside.nii.gz', r'C:outside.nii.gz',
    r'\\server\share\outside.nii.gz',
])
def test_fingerprint_paths_cannot_escape_source(tmp_path, member):
    index = tmp_path / 'source_fingerprints.csv'
    write_index(index, [{**row(), 'image_archive_member': member}])
    with pytest.raises(ValueError, match='Unsafe'):
        fingerprint_lookup(index)


def test_multiple_attached_sources_are_rejected(tmp_path):
    for name in ['one', 'two']:
        folder = tmp_path / name
        folder.mkdir()
        (folder / 'scope.json').write_text('{}')
    with pytest.raises(ValueError, match='exactly one'):
        unique(tmp_path, 'scope.json')
