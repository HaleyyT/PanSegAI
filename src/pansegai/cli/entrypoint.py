"""Lightweight console entry: bind managed models before importing inference code."""
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
from time import perf_counter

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
    route = None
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
    if route is None:
        return cli_main(tokens)
    from pansegai.cli.main import build_parser
    from pansegai.cli.client import preflight
    from pansegai.cli import run_records
    parsed = tokens if tokens[0] == 'infer' else ['infer', '--input', tokens[0], *tokens[1:]]
    args = build_parser().parse_args(parsed)
    folder = args.output_dir.expanduser().resolve() if args.output_dir else None
    try:
        from pansegai.cli.progress import emit
        emit(1, 'start')
        if folder is None:
            raise ValueError('The managed client uses --out <new directory> so every run has complete evidence.')
        if folder.exists() or folder.is_symlink():
            raise ValueError('Choose a new output folder; previous runs are never overwritten.')
        if not args.input.expanduser().is_file():
            raise ValueError(f'Input scan does not exist: {args.input}. Check the path or use examples from START_HERE.html.')
        # Resolve and validate declarations before any model execution. Never
        # assume the configured default modality or unstated acquisition units.
        from pansegai.inference.cli_routing import configure_inference
        args._provided_options = {t.split('=', 1)[0] for t in parsed if t.startswith('--')}
        configure_inference(args)
        run_records.validate_request(args.input,args.modality,args.reference)
        readiness = preflight(route, model_id=args.model or ('totalsegmentator' if args.backend == 'totalsegmentator' else 'nnunet'))
        started_utc = datetime.now(timezone.utc).isoformat()
        started = perf_counter()
        try:
            code = cli_main(tokens)
        except KeyboardInterrupt:
            code = 130
        metadata = evidence = None
        output_error = None
        if code == 0:
            emit(3, 'complete')
            emit(4, 'start')
            try:
                metadata, evidence = run_records.verify_output(folder, run_records.stem(args.input),
                    readiness['models'][args.modality], args.modality)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                code = 1; output_error = str(exc)
                print('Client output verification failed: ' + output_error, file=sys.stderr)
        if folder.is_dir():
            record = run_records.receipt(code=code, modality=args.modality,
                input_path=args.input.expanduser().resolve(), started_utc=started_utc,
                seconds=perf_counter() - started, command=['pansegai', *tokens], readiness=readiness,
                output_error=output_error, evidence=evidence, interface='direct')
            run_records.publish(folder, record)
        if code == 0:
            emit(4, 'complete')
        return code
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print('Client run refused: ' + str(exc), file=sys.stderr)
        return 2
