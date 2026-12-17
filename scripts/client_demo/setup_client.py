"""Python 3.11 setup for Windows, macOS and Linux; run from a fresh clone."""
from pathlib import Path
import argparse
import os
import hashlib
import json
import subprocess
import sys
import venv


def install_packages(root, python, wheelhouse=None, comparators=False):
    """Install only into the caller's client venv; reusable by managed setup."""
    if wheelhouse:
        inventory = json.loads((wheelhouse / 'wheelhouse.json').read_text())
        for name, digest in inventory['files'].items():
            path = (wheelhouse / name).resolve()
            if not path.is_relative_to(wheelhouse.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Offline wheel hash mismatch: {name}')
    environment = os.environ.copy()
    for name in ('PYTHONPATH', 'PANSEGAI_OFFLINE', 'PANSEGAI_ROUTES_CONFIG'):
        environment.pop(name, None)
    if not environment.get('MPLCONFIGDIR'):
        cache = root / '.cache/matplotlib'
        cache.mkdir(parents=True, exist_ok=True)
        environment['MPLCONFIGDIR'] = str(cache)
    def pip(*args):
        subprocess.run([str(python), '-m', 'pip', *map(str, args)], check=True, cwd=root, env=environment)
    location = ['--no-index', '--find-links', str(wheelhouse.resolve())] if wheelhouse else []
    # Windows PyPI publishes the exact bare-version wheels recorded by this
    # delivery profile. The separate CPU index's +cpu local version does not
    # match that seal; do not strip suffixes or relax the model runtime check.
    if sys.platform.startswith('linux'):
        pip('install', *location, *([] if wheelhouse else ['--index-url', 'https://download.pytorch.org/whl/cpu']),
            'torch==2.13.0', 'torchvision==0.28.0')
    requirements = 'client-cpu-totalseg.txt' if comparators else 'client-cpu.txt'
    pip('install', *location, '-r', root / 'requirements' / requirements)
    pip('install', '--no-deps', '--no-build-isolation', root)
    pip('check')
    subprocess.run([str(python), '-m', 'pansegai.cli.main', '--help'], check=True, env=environment)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--venv', type=Path, default=Path('.venv-client'))
    p.add_argument('--wheelhouse', type=Path, help='Optional wheel directory for offline installation on this OS/Python/architecture.')
    p.add_argument('--comparators', action='store_true', help='Also install pinned TotalSegmentator CT/MRI dependencies before offline use.')
    a = p.parse_args()
    if sys.version_info[:2] != (3, 11):
        p.error('Use Python 3.11: Windows: py -3.11; macOS/Linux: python3.11.')
    root = Path(__file__).resolve().parents[2]
    if a.wheelhouse:
        inventory=json.loads((a.wheelhouse/'wheelhouse.json').read_text())
        for name,digest in inventory['files'].items():
            path=(a.wheelhouse/name).resolve()
            if not path.is_relative_to(a.wheelhouse.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                p.error(f'Offline wheel hash mismatch: {name}')
    env = a.venv.resolve()
    if env.exists():
        p.error('Choose a new environment directory; existing environments are not modified.')
    venv.EnvBuilder(with_pip=True).create(env)
    python = env / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    install_packages(root, python, a.wheelhouse, a.comparators)
    print(f'CPU environment ready: {python}')
    print(f'Next: "{python}" scripts/client_demo/verify_models.py --handover <handover-folder>' + (' --comparators' if a.comparators else ''))
    print('Then follow CLIENT_START_HERE.md for the selected single-checkpoint CPU workflow.')


if __name__ == '__main__':
    main()
