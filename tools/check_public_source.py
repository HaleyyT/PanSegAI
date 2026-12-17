"""Check tracked public files for restricted payloads and obvious secret patterns.

This is a publication guard, not a guarantee that every future disclosure is safe.
Findings report paths and rule names, never suspected secret values.
"""
from pathlib import Path
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BLOCKED_ENDINGS = ('.nii', '.nii.gz', '.dcm', '.dicom', '.mha', '.mhd', '.nrrd', '.b2nd', '.npz', '.npy', '.pkl', '.pth', '.pt', '.ckpt', '.onnx', '.engine', '.zip', '.tar', '.tar.gz', '.whl', '.exe', '.dmg', '.pem', '.key', '.p12', '.pfx', '.xlsx')
RULES = {
    'credential_pattern': r'(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{15,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)',
    'authenticated_url': r'https?://[^\s/@:]+:[^\s/@]+@',
    'restricted_asset_or_course_url': r'https?://(?:drive\.google\.com|docs\.google\.com|canvas\.sydney\.edu\.au|[^/\s]+atlassian\.net)/[^\s"<>]+',
    'personal_workspace_path': '/' + 'Users' + r'/[^/\s"\']+',
    'student_email': r'[\w.+-]+@(?:uni\.)?sydney\.edu\.au',
}


def main():
    result = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, check=True, capture_output=True)
    paths = [Path(p) for p in result.stdout.decode().split('\0') if p]
    if not paths:
        raise SystemExit('No tracked files to check; stage the public candidate first.')
    issues = []
    for relative in paths:
        path = ROOT / relative
        name = str(relative)
        if path.is_symlink() or name.lower().endswith(BLOCKED_ENDINGS) or path.name.startswith('.env'):
            issues.append({'path': name, 'rule': 'restricted_payload_or_secret_file'})
            continue
        if path.stat().st_size > 5_000_000:
            issues.append({'path': name, 'rule': 'oversized_public_source'})
        if path.suffix == '.csv' and name != 'docs/results/summary.csv':
            issues.append({'path': name, 'rule': 'unapproved_case_level_export'})
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            issues.append({'path': name, 'rule': 'unexpected_binary'})
            continue
        for rule, pattern in RULES.items():
            if re.search(pattern, text):
                issues.append({'path': name, 'rule': rule})
        if path.suffix == '.ipynb':
            notebook = json.loads(text)
            for cell in notebook.get('cells', []):
                if cell.get('cell_type') == 'code' and (cell.get('outputs') or cell.get('execution_count') is not None):
                    issues.append({'path': name, 'rule': 'executed_notebook_output'})
                    break
    print(json.dumps({'tracked_files_checked': len(paths), 'issues': issues}, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
