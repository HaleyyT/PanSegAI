"""Lightweight console entry: bind managed models before importing inference code."""
import os
from pathlib import Path
import sys

from pansegai.cli.local_setup import managed_routes


def bind_arguments(tokens, route, environ):
    """No cwd discovery, shell interpolation, default modality or recipe override."""
    explicit = []
    devices = []
    for index, token in enumerate(tokens):
        if token == '--config':
            if index + 1 == len(tokens):
                raise ValueError('--config requires a path.')
            explicit.append(tokens[index + 1])
        elif token.startswith('--config='):
            explicit.append(token.split('=', 1)[1])
        if token == '--device':
            if index + 1 == len(tokens):
                raise ValueError('--device requires cpu.')
            devices.append(tokens[index + 1])
        elif token.startswith('--device='):
            devices.append(token.split('=', 1)[1])
    configured = environ.get('PANSEGAI_ROUTES_CONFIG')
    if len(explicit) > 1 or any(Path(p).expanduser().resolve() != route for p in [*explicit, *([configured] if configured else [])]):
        raise ValueError('Configuration conflicts with this setup-owned model bundle. No model fallback allowed.')
    if len(devices) > 1 or any(d != 'cpu' for d in devices) or '--overwrite' in tokens:
        raise ValueError('The managed client requires CPU and preserves previous outputs; no overwrite is allowed.')
    return [*tokens, *([] if explicit else ['--config', str(route)]), *([] if devices else ['--device', 'cpu'])]


def enable_offline(root):
    # Install the audit hook before torch/nnU-Net imports. Child Python workers
    # inherit the same hook through PYTHONPATH, as in the existing client runner.
    import importlib
    os.environ.update(PANSEGAI_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    name = 'pansegai.runtime_offline.sitecustomize'
    guard = importlib.reload(sys.modules[name]) if name in sys.modules else importlib.import_module(name)
    os.environ['PYTHONPATH'] = str(Path(guard.__file__).parent)
    cache = root / '.cache/matplotlib'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(cache)


def main(argv=None):
    tokens = list(sys.argv[1:] if argv is None else argv)
    inference = bool(tokens) and (tokens[0] == 'infer' or tokens[0].lower().endswith(('.nii', '.nii.gz')))
    if inference:
        try:
            route = managed_routes()
            if route is not None:
                tokens = bind_arguments(tokens, route, os.environ)
                enable_offline(Path(sys.prefix).parent)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print('error: ' + str(exc), file=sys.stderr)
            return 2
    from pansegai.cli.main import main as cli_main
    return cli_main(tokens)
