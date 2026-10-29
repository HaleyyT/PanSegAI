"""Discover only the setup-owned environment, never a config in the working directory."""
import hashlib
import json
from pathlib import Path
import sys

BINDING = '.pansegai-client-binding.json'


def source_fingerprint(root):
    digest = hashlib.sha256()
    for path in sorted([*root.glob('requirements/client-*.txt'), *root.glob('start.py'), root / 'pyproject.toml', root / 'setup.py',
                        *root.glob('src/**/*.py'), *root.glob('scripts/client_demo/*.py'),
                        *root.glob('prototype/*.js'), *root.glob('prototype/*.html'),
                        *root.glob('prototype/*.css')]):
        digest.update(path.relative_to(root).as_posix().encode() + b'\0' + path.read_bytes())
    return digest.hexdigest()


def read_object(path, limit=65536):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError('Managed setup records must be small regular files, not symbolic links.')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate key in managed setup record.')
            result[key] = value
        return result
    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
    except json.JSONDecodeError as exc:
        raise ValueError('Invalid JSON in managed setup record; run start.py setup again.') from exc
    if not isinstance(value, dict):
        raise ValueError('Managed setup record must be a JSON object.')
    return value


def managed_routes(prefix=None):
    """Return the byte-pinned routes for this venv, or None for an unmanaged install.

    A damaged managed environment refuses; it must never become legacy CT by
    silently falling back. The current directory does not participate in lookup.
    """
    environment = Path(sys.prefix if prefix is None else prefix).absolute()
    root = environment.parent
    binding = environment / BINDING
    if not binding.exists() and not binding.is_symlink():
        if environment.name == '.venv-client':
            raise ValueError('Managed command binding is missing. Run start.py setup again.')
        return None
    record = read_object(binding)
    state = read_object(root / '.pansegai-client.json')
    owner = read_object(environment / '.pansegai-owner.json')
    manifest = root / 'releases/assets/client-assets-20261028.1.json'
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    expected = {'schema_version': 1, 'software_root': str(root),
                'environment_id': state.get('environment_id'), 'manifest_sha256': manifest_sha}
    if (environment.is_symlink() or environment.name != '.venv-client' or root != root.resolve()
            or record != expected or type(record.get('schema_version')) is not int
            or type(state.get('schema_version')) is not int or state['schema_version'] != 1
            or state.get('software_root') != str(root) or state.get('phase') != 'READY'
            or state.get('manifest_sha256') != manifest_sha
            or not isinstance(state.get('environment_id'), str) or not state['environment_id']
            or owner != {'environment_id': state['environment_id']}
            or state.get('source_fingerprint') != source_fingerprint(root)):
        raise ValueError('Managed setup is incomplete, moved or changed. Run start.py setup again; no fallback allowed.')
    assets = state.get('assets')
    if not isinstance(assets, str) or Path(assets).is_absolute():
        raise ValueError('Managed bundle path must be relative to the software folder.')
    route = root / assets / 'handover/routes.json'
    if route.is_symlink() or not route.resolve().is_relative_to(root):
        raise ValueError('Managed bundle path escapes the software folder.')
    pin = read_object(manifest, limit=1024 * 1024)['files']['handover/routes.json']
    if route.stat().st_size != pin['bytes'] or hashlib.sha256(route.read_bytes()).hexdigest() != pin['sha256']:
        raise ValueError('Managed model routes are missing or changed; no fallback allowed.')
    return route.resolve()
