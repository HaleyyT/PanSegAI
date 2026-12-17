"""Collect teammate evidence without scans/models or automatic sign-off."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import zipfile

REPORTS = {'summary.json', 'SUMMARY.md', 'SUMMARY.html', 'reproduced_row.json',
           'saved-run.json', 'single-case-score.json', 'run-receipt.json',
           'run_registry.csv', 'coverage.json', 'coverage.xml', 'pytest.xml'}


def safe_member(item):
    path = PurePosixPath(item.filename)
    original = getattr(item, 'orig_filename', item.filename)
    if (item.is_dir() or '\\' in original or ':' in original or '\x00' in original or path.is_absolute() or '..' in path.parts
            or stat.S_ISLNK(item.external_attr >> 16)):
        return False
    if 'scan_report' in path.parts or path.suffix.lower() in {'.nii', '.gz', '.dcm', '.dicom', '.pth', '.pt', '.ckpt', '.onnx', '.whl'}:
        return False
    icon = re.fullmatch(r'(keybd_closed|favicon_32)_cb_[0-9a-f]+\.png', path.name)
    coverage = path.parts[:2] == ('qa', 'coverage') and (path.suffix in {'.html', '.css', '.js', '.json'} or bool(icon))
    return path.name in REPORTS or coverage or path.suffix == '.log'


def collect(root):
    root = root.resolve()
    release = json.loads((root/'SOFTWARE_RELEASE.json').read_text(encoding='utf-8'))
    if not isinstance(release, dict):
        raise ValueError('Invalid software release metadata.')
    checks = root/'handover-checks'
    candidates = sorted(p for p in checks.iterdir() if p.is_dir() and not p.is_symlink()
                        and re.fullmatch(r'\d{8}T\d{12}Z', p.name))
    if not candidates:
        raise ValueError('Run start.py acceptance --include-ct first; no handover check found.')
    latest = candidates[-1]  # Do not hide a failed/latest attempt behind an older pass.
    main = json.loads((latest/'summary.json').read_text(encoding='utf-8'))
    if not isinstance(main, dict):
        raise ValueError('Invalid main check summary.')
    archive = latest/'shareable-evidence.zip'
    if archive.is_symlink():
        raise ValueError('Evidence archive must not be a symlink.')
    with zipfile.ZipFile(archive) as source:
        items = source.infolist()
        if len({item.filename for item in items}) != len(items) or sum(i.file_size for i in items) > 100 * 1024**2:
            raise ValueError('Duplicate or oversized evidence archive.')
        if source.testzip() is not None:
            raise ValueError('Damaged evidence archive.')
        payload = [('main/'+item.filename, source.read(item)) for item in items if safe_member(item)]
    cancellations = []
    results = root/'results'
    for folder in sorted(results.iterdir()) if results.is_dir() else []:
        match = re.fullmatch(r'windows-cancel-(mri|ct)-\d+-\d+', folder.name)
        if not match or folder.is_symlink() or not folder.is_dir():
            continue
        record = {'folder':folder.name, 'modality':match[1], 'receipt_status':'MISSING'}
        for name in ['run-receipt.json', 'run_registry.csv']:
            path = folder/name
            if path.is_file() and not path.is_symlink():
                payload.append(('cancellation/'+folder.name+'/'+name, path.read_bytes()))
                if name == 'run-receipt.json':
                    receipt = json.loads(path.read_text(encoding='utf-8'))
                    if not isinstance(receipt, dict):
                        raise ValueError('Invalid cancellation receipt.')
                    record.update(receipt_status=receipt.get('status'), exit_code=receipt.get('exit_code'))
        cancellations.append(record)
    for name in ['WINDOWS_TEST_NOTES.txt', 'WINDOWS_TEST_EXIT_CODES.txt']:
        notes = root/name
        if notes.is_file() and not notes.is_symlink() and notes.stat().st_size <= 65536:
            payload.append((name, notes.read_bytes()))
    summary = {'status':'EVIDENCE_COLLECTED_NOT_CLIENT_SIGNOFF', 'source_release':release,
        'main_source_release':main.get('source_release'),
        'collector_platform':platform.platform(), 'latest_check':latest.name,
        'main_status':main.get('status'), 'both_models_requested':main.get('ct_requested', False),
        'windows_execution_observed':main.get('windows_execution_observed', False),
        'cancellation_attempts':cancellations, 'full_client_acceptance':False,
        'scope':'Cancellation receipts alone do not prove Ctrl+C, worker termination, offline networking or visual review. Review the operator notes; unobserved checks remain pending.'}
    destination = root/'windows-test-returns'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination.mkdir(parents=True, exist_ok=False)
    target = destination/'Windows-test-return.zip'
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in payload:
            bundle.writestr(name, data)
        bundle.writestr('COLLECTION.json', json.dumps(summary, indent=2)+'\n')
    print('Evidence collected, not automatic acceptance. Send this ZIP privately:\n'+str(target), flush=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        collect(args.root)
        return 0
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print('Evidence collection stopped: '+str(exc)+'. Keep local results and send the terminal error privately.')
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
