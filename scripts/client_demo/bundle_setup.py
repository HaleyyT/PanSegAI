"""Discover and unpack only pinned asset members; never execute carrier code."""
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
from tempfile import TemporaryDirectory
import zipfile

from scripts.client_demo.verify_assets import verify_assets


def read_pin(path):
    pin = json.loads(path.read_text())
    files = pin.get('files', {}) if isinstance(pin, dict) else {}
    if not isinstance(pin, dict) or pin.get('schema_version') != 1 or not isinstance(files, dict) or not files or 'handover/routes.json' not in files:
        raise ValueError('Missing pinned client asset manifest.')
    version = pin.get('asset_version')
    if not isinstance(version, str) or len(safe_name(version).parts) != 1:
        raise ValueError('Invalid asset manifest version.')
    for name, record in files.items():
        safe_name(name)
        if not isinstance(record, dict) or type(record.get('bytes')) is not int or record['bytes'] < 0:
            raise ValueError('Invalid pinned asset size.')
        digest = record.get('sha256', '')
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid pinned asset hash.')
    return pin


def safe_name(name):
    p, w = PurePosixPath(name), PureWindowsPath(name)
    if (not name or '\\' in name or ':' in name or any(ord(c) < 32 for c in name)
            or p.is_absolute() or w.drive or w.root or '..' in p.parts
            or p.as_posix() != name.rstrip('/') or p.as_posix() == '.'):
        raise ValueError('Unsafe bundle member: ' + repr(name))
    return p


def archive_members(archive, pin):
    """Validate archive metadata before writing anything; ignore unlisted old code."""
    infos = archive.infolist()
    if len(infos) > 20000:
        raise ValueError('Bundle contains too many archive members.')
    index, aliases = {}, set()
    for info in infos:
        safe_name(info.orig_filename)
        name = info.filename.rstrip('/')
        alias = name.casefold()
        if alias in aliases:
            raise ValueError('Duplicate/case-colliding bundle member: ' + name)
        aliases.add(alias)
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode not in {0, stat.S_IFREG, stat.S_IFDIR} or info.flag_bits & 1:
            raise ValueError('Links, special files and encrypted bundle members are unsupported.')
        if not info.is_dir():
            index[info.filename] = info
    roots = [n[:-len('handover/routes.json')] for n in index if n.endswith('handover/routes.json')]
    if len(roots) != 1:
        raise ValueError('Bundle must contain exactly one handover/routes.json.')
    prefix = roots[0]
    selected = {}
    for name, record in pin['files'].items():
        info = index.get(prefix + name)
        if info is None or info.file_size != record['bytes']:
            raise ValueError('Bundle is missing a pinned asset or has a changed size: ' + name)
        selected[name] = info
    return selected


def unpack_bundle(path, destination, manifest, *, reserve_bytes=2 * 1024**3):
    """Hash every selected member while streaming into a fresh staging directory."""
    pin = read_pin(manifest)
    if destination.exists() or destination.is_symlink():
        raise ValueError('Asset destination already exists; original files will not be overwritten.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        selected = archive_members(archive, pin)
        needed = sum(r['bytes'] for r in pin['files'].values())
        if shutil.disk_usage(destination.parent).free < needed + reserve_bytes:
            raise ValueError('Not enough free space to unpack safely; keep at least 2 GiB spare after extraction.')
        with TemporaryDirectory(prefix='.pansegai-extract-', dir=destination.parent) as temporary:
            staging = Path(temporary) / 'assets'
            staging.mkdir()
            for name, info in selected.items():
                output = staging / name
                output.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with archive.open(info) as source, output.open('xb') as target:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        target.write(block)
                        digest.update(block)
                if digest.hexdigest() != pin['files'][name]['sha256']:
                    raise ValueError('Bundle checksum mismatch: ' + name)
            # Whole-file pin verification remains independent of ZIP CRC checks.
            result = verify_assets(staging, manifest)
            if destination.exists() or destination.is_symlink():
                raise ValueError('Asset destination appeared during extraction; refusing replacement.')
            staging.rename(destination)
    return result


def discover(root, manifest, explicit=None):
    """Only inspect the software folder and its immediate assets/bundle children."""
    pin = read_pin(manifest)
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Place the bundle inside this software folder; outside paths are not used by automatic setup.')
        if path.is_dir():
            verify_assets(path, manifest)
            return 'directory', path
        if path.is_file() and path.suffix.lower() == '.zip':
            with zipfile.ZipFile(path) as archive:
                archive_members(archive, pin)
            return 'archive', path
        raise ValueError('--bundle must name an existing asset folder or ZIP.')
    folders = [root, root / 'assets']
    folders += [p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.')]
    if (root / 'assets').is_dir():
        folders += [p for p in (root / 'assets').iterdir() if p.is_dir()]
    directories = {p.resolve() for p in folders if p.resolve().is_relative_to(root.resolve()) and (p / 'handover/routes.json').is_file()}
    if len(directories) > 1:
        raise ValueError('More than one extracted model bundle found. Use --bundle to choose one explicitly.')
    if directories:
        path = directories.pop()
        verify_assets(path, manifest)
        return 'directory', path
    candidates = []
    for path in sorted(root.glob('*.zip')):
        with zipfile.ZipFile(path) as archive:
            if any(i.filename.endswith('handover/routes.json') for i in archive.infolist()):
                candidates.append(path)
    if len(candidates) != 1:
        raise ValueError('Put ONE supplied model-bundle ZIP (or its extracted folder) inside this software folder, then run setup again. No model download was attempted.')
    with zipfile.ZipFile(candidates[0]) as archive:
        archive_members(archive, pin)
    return 'archive', candidates[0]
