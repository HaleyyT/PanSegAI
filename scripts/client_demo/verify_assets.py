"""Verify a versioned private asset folder without downloading or running models."""
from pathlib import Path, PurePosixPath, PureWindowsPath
import argparse
import hashlib
import json
import re


def verify_assets(root: Path, manifest: Path) -> dict:
    root = root.expanduser().resolve()
    value = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or value.get('schema_version') != 1 or not isinstance(value.get('files'), dict) or not value['files']:
        raise ValueError('Invalid or empty asset manifest.')
    total = 0
    for name, record in value['files'].items():
        relative = Path(name)
        posix, windows = PurePosixPath(name), PureWindowsPath(name)
        if (not name or posix.root or windows.root or windows.drive
                or '..' in posix.parts or '..' in windows.parts):
            raise ValueError('Unsafe asset path: ' + name)
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Asset path escapes the chosen folder: ' + name)
        if not isinstance(record, dict) or not re.fullmatch(r'[0-9a-f]{64}', str(record.get('sha256', ''))):
            raise ValueError('Invalid asset digest: ' + name)
        if not path.is_file() or path.stat().st_size != record.get('bytes'):
            raise ValueError('Missing or changed asset: ' + name)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != record['sha256']:
            raise ValueError('Asset checksum mismatch: ' + name)
        total += record['bytes']
    return {'status': 'ASSET_INTEGRITY_PASS', 'asset_version': value['asset_version'],
            'files_checked': len(value['files']), 'bytes_checked': total,
            'inference_run': False, 'network_used': False,
            'scope': 'Asset identity only; installed runtime and client acceptance are separate checks.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parents[2] / 'releases/assets/client-assets-20261028.1.json')
    args = parser.parse_args(argv)
    try:
        result = verify_assets(args.assets_dir, args.manifest)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, 'Asset verification failed: ' + str(exc) + '\n')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
