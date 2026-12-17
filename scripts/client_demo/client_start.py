"""Prepare local assets once; no activation, path exports or manual extraction."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import uuid
import venv
import zipfile
from tempfile import NamedTemporaryFile
from datetime import datetime, timezone

from scripts.client_demo.bundle_setup import discover, unpack_bundle, read_pin
from scripts.client_demo.verify_assets import verify_assets
from scripts.client_demo.setup_client import install_packages
from pansegai.cli.local_setup import BINDING, source_fingerprint

ROOT = Path(__file__).resolve().parents[2]
STATE = '.pansegai-client.json'


def client_python(root):
    return root / '.venv-client' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def command(argv, root, *, offline=False):
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.pop('PANSEGAI_ROUTES_CONFIG', None)
    env.pop('PANSEGAI_OFFLINE', None)
    if not env.get('MPLCONFIGDIR'):
        cache = root / '.cache/matplotlib'
        cache.mkdir(parents=True, exist_ok=True)
        env['MPLCONFIGDIR'] = str(cache)
    if offline:
        env.update(PANSEGAI_OFFLINE='1', CUDA_VISIBLE_DEVICES='',
                   PYTHONPATH=str(root / 'src/pansegai/runtime_offline'))
    print('> ' + subprocess.list2cmdline([str(a) for a in argv]), flush=True)
    subprocess.run([str(a) for a in argv], cwd=root, env=env, check=True)


@contextmanager
def setup_lock(root):
    path = root / '.pansegai-setup.lock'
    try:
        stream = path.open('x')
    except FileExistsError as exc:
        raise ValueError('Another setup is running (or was interrupted). Do not start a duplicate; check .pansegai-setup.lock first.') from exc
    try:
        with stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        path.unlink()


def save_state(root, state):
    save_record(root / STATE, state)


def save_record(path, state):
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', dir=path.parent, prefix='.pansegai-state-', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(state, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_state(root, manifest):
    path = root / STATE
    if path.is_symlink():
        raise ValueError('Setup state must not be a symbolic link.')
    state = json.loads(path.read_text())
    if (not isinstance(state, dict) or type(state.get('schema_version')) is not int or state.get('schema_version') != 1
            or state.get('manifest_sha256') != hashlib.sha256(manifest.read_bytes()).hexdigest()
            or state.get('software_root') != str(root)):
        raise ValueError('Setup state does not match this folder/pinned bundle. Use a fresh software folder and run setup.')
    assets = (root / state['assets']).resolve()
    if not assets.is_relative_to(root) or not (assets / 'handover/routes.json').is_file():
        raise ValueError('Saved bundle location is missing or escapes this software folder; run setup in a fresh folder.')
    return state, assets


def verify_owner(root, state):
    environment = root / '.venv-client'
    owner = environment / '.pansegai-owner.json'
    if (environment.is_symlink() or not environment.resolve().is_relative_to(root)
            or not owner.is_file() or owner.is_symlink()
            or json.loads(owner.read_text()) != {'environment_id': state['environment_id']}):
        raise ValueError('Existing environment ownership does not match setup; it was not modified.')


def setup(root, manifest, args):
    if sys.version_info[:2] != (3, 11):
        raise ValueError('Setup needs Python 3.11. Windows: py -3.11 start.py setup; macOS/Linux: python3.11 start.py setup.')
    if sys.maxsize <= 2**32 or (sys.platform == 'win32' and platform.machine().lower() not in {'amd64', 'x86_64'}):
        raise ValueError('Use 64-bit Python 3.11; the Windows package target is x64 Intel/AMD, not Windows ARM or 32-bit Python.')
    python = client_python(root)
    pin = read_pin(manifest)
    with setup_lock(root):
        state_path = root / STATE
        if state_path.exists():
            state, assets = load_state(root, manifest)
            verify_assets(assets, manifest)
        else:
            if python.parent.parent.exists():
                raise ValueError('An unmanaged .venv-client already exists. It was not modified; use a fresh software folder.')
            kind, path = discover(root, manifest, args.bundle)
            if not path.resolve().is_relative_to(root):
                raise ValueError('Place the bundle ZIP/folder inside this software folder before setup.')
            assets = path
            if kind == 'archive':
                assets = root / 'assets' / pin['asset_version']
                if not assets.parent.resolve().is_relative_to(root):
                    raise ValueError('The assets folder points outside this software folder; nothing extracted.')
                print('Verifying and extracting pinned assets. The original ZIP is kept; old carrier code is ignored.', flush=True)
                unpack_bundle(path, assets, manifest)
            state = {'schema_version': 1, 'software_root': str(root), 'environment_id': uuid.uuid4().hex,
                'assets': assets.relative_to(root).as_posix(), 'asset_version': pin['asset_version'],
                'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(), 'phase': 'PREPARED'}
            save_state(root, state)
        fingerprint = source_fingerprint(root)
        if state.get('phase') == 'READY' and state.get('source_fingerprint') == fingerprint and python.is_file():
            verify_owner(root, state)
            print('Reusing the verified runtime; QA-tool presence is checked separately.', flush=True)
        else:
            wheelhouse = assets / 'wheelhouse'
            # The supplied cache is Mac arm64 only. Other systems install the
            # same pins online; exact sealed runtime checks still decide readiness.
            use_cache = sys.platform == 'darwin' and platform.machine() == 'arm64' and (wheelhouse / 'wheelhouse.json').is_file()
            if not use_cache and args.offline:
                raise ValueError('No compatible offline wheel cache is provided for this platform. No packages installed.')
            environment = python.parent.parent
            owner = environment / '.pansegai-owner.json'
            if environment.exists():
                verify_owner(root, state)
            else:
                environment.mkdir()
                with owner.open('x') as stream:
                    json.dump({'environment_id': state['environment_id']}, stream)
            state['phase'] = 'INSTALLING'
            save_state(root, state)
            # Resume an interrupted owned installation; never clear/adopt a venv.
            venv.EnvBuilder(with_pip=True).create(environment)
            install_packages(root, python, wheelhouse if use_cache else None, comparators=True)
        if not args.without_qa:
            install = [str(python), '-m', 'pip', 'install', '-r', str(root / 'requirements/client-qa.txt')]
            if args.offline:
                install += ['--no-index', '--find-links', str(assets / 'wheelhouse')]
            command(install, root)
        command([python, '-m', 'pip', 'check'], root)
        command([python, root / 'scripts/client_demo/verify_models.py', '--handover', assets / 'handover', '--comparators'], root)
        command([python, '-m', 'pansegai.cli.client', '--check', '--config', assets / 'handover/routes.json'], root)
        state.update(phase='READY', source_fingerprint=fingerprint, qa_tools=not args.without_qa,
                     verified_utc=datetime.now(timezone.utc).isoformat())
        save_state(root, state)
        save_record(python.parent.parent / BINDING, {
            'schema_version': 1, 'software_root': str(root),
            'environment_id': state['environment_id'], 'manifest_sha256': state['manifest_sha256']})
        print('SETUP_READY. Next: ' + ('py -3.11' if os.name == 'nt' else 'python3.11') + ' start.py', flush=True)
        print('Readiness is not accuracy, clinical approval or full client sign-off.', flush=True)


def open_terminal(root):
    """Enable the owned console command only for a dedicated child terminal."""
    environment = os.environ.copy()
    environment['PATH'] = str(client_python(root).parent) + os.pathsep + environment.get('PATH', '')
    for name in ('PYTHONPATH', 'PANSEGAI_ROUTES_CONFIG', 'PANSEGAI_OFFLINE'):
        environment.pop(name, None)
    shell = [str(Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/cmd.exe'), '/D', '/K'] if sys.platform == 'win32' else ['/bin/bash', '--noprofile', '--norc', '-i']
    print('PANSEGAI TERMINAL READY. Run: pansegai "scan.nii.gz" --out results/run-01\nType exit to return to your previous terminal. No permanent settings changed.', flush=True)
    return subprocess.run(shell, cwd=root, env=environment).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='run', choices=['setup', 'check', 'run', 'test', 'terminal', 'acceptance', 'replay', 'collect-windows'])
    parser.add_argument('--include-ct', action='store_true', help='With acceptance: include the longer CT CPU rehearsal.')
    parser.add_argument('--checks-only', action='store_true', help='With acceptance: QA/rejection/table replay only, no fresh inference.')
    parser.add_argument('--shell', action='store_true', help='With setup: also open a ready terminal for pansegai <input> --out <dir>.')
    parser.add_argument('--bundle', type=Path, help='Only needed if more than one local bundle is present.')
    parser.add_argument('--offline', action='store_true', help='Setup only from a compatible supplied cache; never download packages.')
    parser.add_argument('--without-qa', action='store_true', help='Runtime-only setup; useful when QA wheels are not cached offline.')
    parser.add_argument('--docker', action='store_true', help='With test: include public source-only Docker build/smoke.')
    args = parser.parse_args(argv)
    if args.shell and args.action != 'setup':
        parser.error('--shell is only for setup; use start.py terminal for later command sessions.')
    if (args.include_ct or args.checks_only) and args.action != 'acceptance':
        parser.error('--include-ct and --checks-only are only for acceptance.')
    root = ROOT
    manifest = root / 'releases/assets/client-assets-20261028.1.json'
    try:
        if args.action == 'setup':
            setup(root, manifest, args)
            return open_terminal(root) if args.shell else 0
        state, assets = load_state(root, manifest)
        python = client_python(root)
        if state.get('phase') != 'READY' or not python.is_file() or state.get('source_fingerprint') != source_fingerprint(root):
            raise ValueError('Setup is incomplete or this software changed. Run start.py setup again; earlier results are preserved.')
        verify_owner(root, state)
        if args.action == 'collect-windows':
            command([python, '-m', 'pansegai.cli.windows_evidence', '--root', root], root)
            return 0
        if args.action == 'replay':
            output = root/'handover-checks'/('validation-row-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
            print('Reproducing the original 100-case MRI fold 1 DEVELOPMENT VALIDATION row from saved masks; no fresh inference or held-out scoring.',flush=True)
            command([python, root/'scripts/client_demo/replay_validation.py','--handover',assets/'handover','--out',output],root)
            return 0
        if args.action == 'terminal':
            from pansegai.cli.local_setup import managed_routes
            managed_routes(python.parent.parent)
            return open_terminal(root)
        if args.action in {'test','acceptance'}:
            if not state.get('qa_tools'):
                raise ValueError('QA tools were not installed. Run start.py setup online without --without-qa first.')
            if args.action == 'acceptance':
                command([python, root/'scripts/client_demo/acceptance.py', '--assets-dir', assets,
                    *(['--docker'] if args.docker else []), *(['--include-ct'] if args.include_ct else []),
                    *(['--checks-only'] if args.checks_only else [])], root)
            else:
                command([python, root / 'run_tests.py', '--assets-dir', assets, '--mutations',
                         *(['--docker'] if args.docker else [])], root)
        else:
            if args.action == 'check':
                verify_assets(assets, manifest)
            command([python, '-m', 'pansegai.cli.main', 'client-studio', '--config', assets / 'handover/routes.json']
                    if args.action == 'run' else [python, '-m', 'pansegai.cli.client', '--check', '--config', assets / 'handover/routes.json'],
                    root, offline=True)
        return 0
    except KeyboardInterrupt:
        return 130
    except subprocess.CalledProcessError as exc:
        print(f'Command failed (exit {exc.returncode}); earlier files are preserved. See the message above.', file=sys.stderr)
        return exc.returncode if exc.returncode > 0 else 1
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print('Setup/client error: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
