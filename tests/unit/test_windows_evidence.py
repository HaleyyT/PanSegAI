"""Private pixel/model files and false acceptance must never enter return evidence."""
import json
from pathlib import Path
import zipfile

import pytest
from pansegai.cli import windows_evidence as evidence


@pytest.fixture
def project(tmp_path):
    root = tmp_path/'Software with spaces'; root.mkdir()
    (root/'SOFTWARE_RELEASE.json').write_text('{"source_commit":"fixture"}')
    folder = root/'handover-checks/20261030T010203123456Z'; folder.mkdir(parents=True)
    (folder/'summary.json').write_text(json.dumps({'status':'TECHNICAL_SCOPE_PASSED_CLIENT_DOD_PARTIAL',
        'ct_requested':True,'windows_execution_observed':True}))
    with zipfile.ZipFile(folder/'shareable-evidence.zip','w') as bundle:
        for name in ['summary.json','qa/pytest.xml','qa/coverage/index.html','MRI_T2-inference.log']:
            bundle.writestr(name,'synthetic fixture')
        for name in ['scan.nii.gz','model.pth','overlay.png','scan_report/summary.json','../escape.log','C:\\secret.log']:
            bundle.writestr(name,'must not be returned')
    for modality in ['mri','ct']:
        attempt = root/f'results/windows-cancel-{modality}-123-456'; attempt.mkdir(parents=True)
        (attempt/'run-receipt.json').write_text('{"status":"FAILED","exit_code":130}')
        (attempt/'run_registry.csv').write_text('synthetic cancellation receipt')
        (attempt/'prediction.nii.gz').write_bytes(b'private pixels')
    (root/'WINDOWS_TEST_NOTES.txt').write_text('Workers NOT VERIFIED')
    (root/'WINDOWS_TEST_EXIT_CODES.txt').write_text('MRI_CANCEL_EXIT=130')
    return root,folder


def test_collection_is_one_zip_with_observations_not_automatic_signoff(project):
    root,_=project
    target=evidence.collect(root)
    with zipfile.ZipFile(target) as bundle:
        names=bundle.namelist();summary=json.loads(bundle.read('COLLECTION.json'))
        assert bundle.testzip() is None
        assert 'WINDOWS_TEST_NOTES.txt' in names and 'WINDOWS_TEST_EXIT_CODES.txt' in names
        assert sum(name.endswith('run-receipt.json') for name in names)==2
        assert not any(name.endswith(('.nii.gz','.pth','.png')) or '..' in Path(name).parts or 'scan_report' in name for name in names)
        assert summary['status']=='EVIDENCE_COLLECTED_NOT_CLIENT_SIGNOFF'
        assert summary['full_client_acceptance'] is False
        assert summary['both_models_requested'] and len(summary['cancellation_attempts'])==2
        assert all(a['exit_code']==130 for a in summary['cancellation_attempts'])
        assert 'worker termination' in summary['scope']
    assert evidence.main(['--root',str(root)])==0  # New destination; preserve earlier return.
    assert target.is_file() and len(list((root/'windows-test-returns').iterdir()))==2


def test_newest_failed_main_is_not_hidden_by_older_pass(project):
    root,_=project
    newest=root/'handover-checks/20261030T020203123456Z';newest.mkdir()
    (newest/'summary.json').write_text('{"status":"FAIL","ct_requested":false}')
    with zipfile.ZipFile(newest/'shareable-evidence.zip','w') as bundle:bundle.writestr('summary.json','{"status":"FAIL"}')
    (root/'handover-checks/validation-row-zzz').mkdir()
    with zipfile.ZipFile(evidence.collect(root)) as bundle:
        summary=json.loads(bundle.read('COLLECTION.json'))
        assert summary['main_status']=='FAIL' and summary['latest_check']==newest.name
        assert not summary['both_models_requested'] and not summary['windows_execution_observed']


def test_missing_unexpected_and_unrequested_cancellation_remain_visible(project):
    root,_=project
    (root/'results/windows-cancel-mri-123-456/run-receipt.json').unlink()
    (root/'results/windows-cancel-ct-123-456/run-receipt.json').write_text('{"status":"SUCCESS","exit_code":0}')
    (root/'results/unrelated-private-run').mkdir()
    with zipfile.ZipFile(evidence.collect(root)) as bundle:
        records=json.loads(bundle.read('COLLECTION.json'))['cancellation_attempts']
        assert {a['receipt_status'] for a in records}=={'MISSING','SUCCESS'}
        assert json.loads(bundle.read('COLLECTION.json'))['full_client_acceptance'] is False


@pytest.mark.parametrize('kind',['no-main','bad-json','bad-zip','duplicate','oversized','damaged'])
def test_missing_or_invalid_evidence_fails_without_success_zip(project,monkeypatch,kind):
    root,folder=project
    if kind=='no-main':(folder/'summary.json').unlink();folder.rename(folder.with_name('not-an-acceptance-folder'))
    elif kind=='bad-json':(folder/'summary.json').write_text('invalid')
    elif kind=='bad-zip':(folder/'shareable-evidence.zip').write_bytes(b'invalid')
    elif kind=='duplicate':
        with zipfile.ZipFile(folder/'shareable-evidence.zip','a') as bundle:
            with pytest.warns(UserWarning):bundle.writestr('summary.json','duplicate')
    elif kind=='oversized':
        original=zipfile.ZipFile.infolist
        def large(self):
            items=original(self);items[0].file_size=101*1024**2;return items
        monkeypatch.setattr(zipfile.ZipFile,'infolist',large)
    else:monkeypatch.setattr(zipfile.ZipFile,'testzip',lambda self:'corrupt-entry')
    assert evidence.main(['--root',str(root)])==2
    assert not (root/'windows-test-returns').exists()


@pytest.mark.parametrize('name',['/absolute.log','../escape.log','a/../../escape.log','a\\secret.log',
    'scan_report/summary.json','model.pth','scan.nii.gz','view.html','overlay.png','folder/'])
def test_member_allowlist_rejects_unsafe_paths_pixels_models_and_viewers(name):
    assert evidence.safe_member(zipfile.ZipInfo(name)) is False


def test_symlink_archive_member_is_not_returned():
    item=zipfile.ZipInfo('qa/symlink.log');item.external_attr=0o120777 << 16
    assert not evidence.safe_member(item)


@pytest.mark.parametrize('path',['SOFTWARE_RELEASE.json', 'handover-checks/20261030T010203123456Z/summary.json', 'results/windows-cancel-mri-123-456/run-receipt.json'])
def test_non_object_json_fails_before_publication(project,path):
    root,_=project;(root/path).write_text('[]')
    assert evidence.main(['--root',str(root)])==2
    assert not (root/'windows-test-returns').exists()


@pytest.mark.parametrize('name',['qa/coverage/keybd_closed_cb_900cfef5.png','qa/coverage/favicon_32_cb_c827f16f.png'])
def test_only_known_coverage_icons_are_allowed(name):
    assert evidence.safe_member(zipfile.ZipInfo(name))
    assert not evidence.safe_member(zipfile.ZipInfo('qa/coverage/scan.png'))
    assert not evidence.safe_member(zipfile.ZipInfo('C:/private.log'))


def test_notes_size_limit_and_absent_results_do_not_fabricate_observations(project):
    root,_=project
    for folder in (root/'results').iterdir():
        for path in folder.iterdir():path.unlink()
        folder.rmdir()
    (root/'results').rmdir()
    (root/'WINDOWS_TEST_NOTES.txt').write_bytes(b'x'*65537)
    with zipfile.ZipFile(evidence.collect(root)) as bundle:
        assert 'WINDOWS_TEST_NOTES.txt' not in bundle.namelist()
        assert json.loads(bundle.read('COLLECTION.json'))['cancellation_attempts']==[]
