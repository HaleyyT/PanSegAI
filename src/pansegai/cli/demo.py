"""Client-facing, CPU-first CLI over the same guarded fold-2 inference engine."""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

from pansegai.inference.backends import NNUNetV2Backend, choose_device, _sha256_file
from pansegai.inference.cancellation import RunCancellation
from pansegai.inference.demo import (map_reference_labels, prediction_metrics,
                                     live_binary_metrics, render_demo_views)
from pansegai.inference.fold2 import validate_fold2_demo_request, validate_fold2_demo_reference
from pansegai.inference.runner import run_inference
from pansegai.inference.uploads import classify_upload, validate_case_id


class Terminal:
    def __init__(self, no_color=False):
        self.color = sys.stderr.isatty() and not no_color and 'NO_COLOR' not in os.environ

    def line(self, text):
        print(text, file=sys.stderr, flush=True)

    def heading(self):
        self.line(('\033[1;36m' if self.color else '') + 'PANSEGAI  /  CLIENT CLI' + ('\033[0m' if self.color else ''))
        self.line('Whole pancreas, tumour included | Fold 2 | Research use only')

    @contextmanager
    def stage(self, number, label):
        started, stop = perf_counter(), Event()
        self.line(f'[{number}/4] {label}')
        def tick():
            frames = '|/-\\'
            i = 0
            while not stop.wait(.2):
                sys.stderr.write(f'\r  {frames[i % 4]} {label}  {perf_counter()-started:.0f}s elapsed')
                sys.stderr.flush()
                i += 1
        thread = Thread(target=tick, daemon=True) if sys.stderr.isatty() else None
        if thread:
            thread.start()
        try:
            yield
        finally:
            stop.set()
            if thread:
                thread.join()
                sys.stderr.write('\r\033[2K')
            self.line(f'    Stage elapsed: {perf_counter()-started:.1f}s')


def add_commands(commands):
    configure = commands.add_parser('configure', help='Save model paths once for client demos.')
    configure.add_argument('--config', type=Path, default=Path('pansegai.json'))
    configure.add_argument('--model-bundle', type=Path, required=True)
    configure.add_argument('--protocol-manifest', type=Path, required=True)
    doctor = commands.add_parser('doctor', help='Check installed dependencies, model and CPU readiness without inference.')
    demo = commands.add_parser('demo', help='Guided or scripted CT inference; CPU is the default.')
    for parser in (doctor, demo):
        parser.add_argument('--config', type=Path)
        parser.add_argument('--model-bundle', type=Path)
        parser.add_argument('--protocol-manifest', type=Path)
        parser.add_argument('--device', choices=['cpu','auto','cuda','mps'], default='cpu')
        parser.add_argument('--json', action='store_true', help='Write machine-readable JSON to stdout; progress goes to stderr.')
        parser.add_argument('--no-color', action='store_true')
    demo.add_argument('--input', type=Path, help='CT .nii or .nii.gz; required unless interactive.')
    demo.add_argument('--reference', type=Path, help='Optional original reference mask.')
    demo.add_argument('--case-id', help='Display label, or exact frozen case ID in verified mode.')
    demo.add_argument('--mode', choices=['general','verified'], default='general')
    demo.add_argument('--tta', choices=['off','on'], default='off', help='Off is faster; changes prediction relative to full augmentation.')
    demo.add_argument('--output-dir', type=Path, help='New output directory; existing results are never overwritten.')
    demo.add_argument('--interactive', action='store_true', help='Prompt for scan, reference and run settings.')
    inspect = commands.add_parser('inspect', help='Read a completed CLI result without running a model.')
    inspect.add_argument('output_dir', type=Path)
    inspect.add_argument('--json', action='store_true')


def model_paths(args):
    settings = {}
    base = Path.cwd()
    if args.config:
        config = args.config.expanduser().resolve()
        settings = json.loads(config.read_text())
        if not isinstance(settings, dict) or settings.get('schema_version') != 1:
            raise ValueError('Config must be a version-1 JSON object. Run pansegai configure.')
        base = config.parent
    paths = []
    for key in ('model_bundle', 'protocol_manifest'):
        explicit = getattr(args, key)
        value = explicit or settings.get(key)
        if not value:
            raise ValueError(f'Missing {key}. Use --config or provide model paths.')
        path = Path(value).expanduser()
        paths.append((path if path.is_absolute() else (Path.cwd() if explicit else base)/path).resolve())
    return paths


def check_model(model, manifest):
    contract, _, _ = NNUNetV2Backend(model)._load_contract()
    if contract.get('frozen_manifest_sha256') != _sha256_file(manifest):
        raise ValueError('Protocol manifest SHA-256 does not match the model bundle.')
    if dict(contract['target_mapping']) != {'0': 0, '1': 1, '2': 1}:
        raise ValueError('Client demo requires corrected whole-pancreas mapping 0->0, 1->1, 2->1.')
    return contract


def configure(args):
    model = args.model_bundle.expanduser().resolve()
    manifest = args.protocol_manifest.expanduser().resolve()
    check_model(model, manifest)
    destination = args.config.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf8') as stream:
        json.dump({'schema_version': 1, 'model_bundle': str(model), 'protocol_manifest': str(manifest)}, stream, indent=2)
        stream.write('\n')
    print(f'Configuration saved: {destination}\nNext: pansegai doctor --config "{destination}" --device cpu')
    return 0


def doctor(args):
    terminal = Terminal(args.no_color)
    terminal.heading()
    model, manifest = model_paths(args)
    contract = check_model(model, manifest)
    import torch
    predictor = shutil.which('nnUNetv2_predict')
    if predictor is None:
        candidate = Path(sys.executable).parent / 'nnUNetv2_predict'
        predictor = str(candidate) if candidate.is_file() else None
    if not predictor:
        raise ValueError('nnU-Net command is missing. Install the wheel with its [nnunet] extra.')
    resolved = choose_device(args.device, allow_mps=True)
    data = {'status':'ready', 'pansegai':version('pansegai'), 'python':platform.python_version(),
            'torch':str(torch.__version__), 'torch_cuda_build':torch.version.cuda,
            'available_devices':['cpu'] + (['cuda'] if torch.cuda.is_available() else []) + (['mps'] if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else []), 'nnunetv2':version('nnunetv2'), 'requested_device':args.device,
            'resolved_device':resolved, 'cpu_logical_cores':os.cpu_count(), 'platform':platform.platform(),
            'model_bundle':str(model), 'checkpoint_sha256':contract['checkpoint_final_sha256'],
            'manifest_sha256':_sha256_file(manifest), 'target_mapping':contract['target_mapping'], 'fold':2,
            'note':'Readiness check only; no inference or runtime guarantee.'}
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        for key, value in data.items():
            print(f'{key.replace("_", " ")}: {value}')
    return 0


def prompt(label, default=''):
    answer = input(label + (f' [{default}]' if default else '') + ': ').strip()
    return answer or default


def interactive(args):
    if not sys.stdin.isatty():
        raise ValueError('--interactive requires a terminal; provide flags for scripts.')
    value = prompt('CT NIfTI path', str(args.input or ''))
    args.input = Path(value).expanduser() if value else None
    value = prompt('Reference mask path (Enter to omit)', str(args.reference or ''))
    args.reference = Path(value).expanduser() if value else None
    args.case_id = prompt('Case label', args.case_id or 'scan')
    args.mode = prompt('Upload mode: general / verified', args.mode)
    args.device = prompt('Device: cpu / cuda / mps / auto', args.device)
    args.tta = prompt('Mirrored augmentation: off / on', args.tta)
    args.output_dir = Path(prompt('New output directory', str(args.output_dir or ('demo-results/'+args.case_id+'-'+datetime.now().strftime('%Y%m%d-%H%M%S'))))).expanduser()
    if prompt('Start this run? yes / no', 'yes').lower() != 'yes':
        raise KeyboardInterrupt


def print_result(data, as_json=False):
    if as_json:
        print(json.dumps(data, indent=2))
        return
    label = 'SAVED RESULT — no new inference' if data.get('result_kind') == 'saved' else 'COMPLETED'
    print(f'\n{label}  |  Whole pancreas including tumour')
    print(f"Case: {data['case_id']} | Device: {data['device']} | TTA: {data['tta']} | Total: {data['runtime_seconds']:.1f}s")
    print(f"Training exposure: {data['upload_context']['training_exposure']}")
    metrics = data['metrics']
    for name, key, unit in [('Predicted volume','prediction_volume_ml','mL'),('Foreground voxels','predicted_foreground_voxels',''),('Connected components','predicted_component_count',''),('Dice','dice',''),('HD95','hd95_mm','mm'),('Precision','precision',''),('Recall','recall',''),('IoU','iou','')]:
        value = metrics.get(key)
        value = f'{value:.4f} {unit}'.strip() if isinstance(value, float) else str(value) if value is not None else 'Not evaluated'
        print(f'  {name:22} {value}')
    print(f"Outputs: {data['output_dir']}\nViewer: {Path(data['output_dir']) / 'report/index.html'}")


def demo(args):
    terminal = Terminal(args.no_color)
    terminal.heading()
    if args.interactive and args.json:
        raise ValueError('Use --interactive for guided prompts or --json for scripted output, not both.')
    if args.interactive:
        interactive(args)
    if args.input is None or args.output_dir is None:
        raise ValueError('--input and --output-dir are required (or use --interactive).')
    if args.mode not in {'general','verified'} or args.tta not in {'off','on'}:
        raise ValueError('Choose mode general/verified and augmentation off/on.')
    args.case_id = args.case_id or 'scan'
    validate_case_id(args.case_id)
    model, manifest = model_paths(args)
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise ValueError('Output directory already exists. Choose a new directory; previous evidence is preserved.')
    control = RunCancellation()
    started = perf_counter()
    with terminal.stage(1, 'Validate input, target and model bundle'):
        contract = check_model(model, manifest)
        device = choose_device(args.device, allow_mps=True)
        if args.mode == 'verified':
            verified = validate_fold2_demo_request(input_path=args.input, model_root=model, protocol_manifest=manifest, case_id=args.case_id)
            if args.reference:
                validate_fold2_demo_reference(args.reference, verified.manifest_row)
            context = {'mode':'verified', 'training_exposure':'HELD_OUT_BY_FOLD_2', 'source_identity':'FROZEN_BYTE_MATCH', 'dataset':'MSD Task07'}
        else:
            context = classify_upload(args.input, case_id=args.case_id, original_filename=args.input.name, protocol_manifest=manifest, contract=contract)
        context['reference_identity'] = ('FROZEN_BYTE_MATCH' if args.mode == 'verified' else 'USER_SUPPLIED_GEOMETRY_AND_LABELS_CHECKED') if args.reference else 'NOT_PROVIDED'
        terminal.line(f'    Device: {device} | TTA: {args.tta} | Exposure: {context["training_exposure"]}')
        terminal.line('    Ctrl+C stops the predictor and its workers. No percentage or finish time is estimated.')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()  # Exclusive claim: never overwrite a previous output directory.
    try:
        with TemporaryDirectory(prefix='.working-', dir=output) as temporary:
            stage = Path(temporary)
            reference = None
            if args.reference:
                reference = map_reference_labels(reference_path=args.reference, image_path=args.input,
                    target_mapping=dict(contract['target_mapping']), output_path=stage/'reference_merged.nii.gz')
            with terminal.stage(2, 'Run nnU-Net inference'):
                backend = NNUNetV2Backend(model, demo_case_id=args.case_id if args.mode == 'verified' else None,
                    disable_tta=args.tta == 'off', preprocessing_workers=1, export_workers=1, cancellation=control)
                artifacts = run_inference(args.input, stage/'prediction.nii.gz', backend=backend, device=device)
            with terminal.stage(3, 'Measure prediction and export multi-slice evidence'):
                metrics = live_binary_metrics(artifacts.mask_path, reference) if reference else prediction_metrics(artifacts.mask_path)
                metadata = artifacts.metadata
                metadata['output']['mask_path'] = str(output/'prediction.nii.gz')
                metadata['output']['metadata_path'] = str(output/'prediction.json')
                metadata['upload_context'] = context
                metadata['hardware'] = {'platform':platform.platform(), 'processor':platform.processor(), 'cpu_logical_cores':os.cpu_count(), 'execution_device':device}
                if args.reference:
                    metadata['reference'] = {'path':str(args.reference.expanduser().resolve()), 'sha256':_sha256_file(args.reference.expanduser().resolve()), 'mapping':contract['target_mapping']}
                artifacts.metadata_path.write_text(json.dumps(metadata, indent=2)+'\n')
                render_demo_views(image_path=args.input, prediction_path=artifacts.mask_path, reference_path=reference,
                    output_dir=stage/'report', title=f'PanSegAI | {args.case_id} | corrected whole pancreas',
                    target_name=str(contract['target_mapping_version']), label_names={1:'pancreas + tumour union'}, run_metadata_path=artifacts.metadata_path)
                (stage/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
            with terminal.stage(4, 'Publish completed artifacts'):
                result = {'schema_version':1, 'status':'success', 'result_kind':'fresh', 'case_id':args.case_id,
                    'device':device, 'requested_device':args.device, 'tta':args.tta, 'fold':2,
                    'target_mapping':contract['target_mapping'], 'upload_context':context,
                    'reference_present':reference is not None, 'runtime_seconds':round(perf_counter()-started,3),
                    'metrics':metrics, 'output_dir':str(output), 'mask':'prediction.nii.gz', 'metadata':'prediction.json', 'viewer':'report/index.html'}
                for path in stage.iterdir():
                    shutil.move(str(path), output/path.name)
                (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    except BaseException:
        shutil.rmtree(output)
        raise
    print_result(result, args.json)
    return 0


def dispatch(args):
    try:
        if args.command == 'configure':
            return configure(args)
        if args.command == 'doctor':
            return doctor(args)
        if args.command == 'inspect':
            path = args.output_dir.expanduser().resolve()
            data = json.loads((path/'result.json').read_text())
            data['output_dir'] = str(path)
            data['result_kind'] = 'saved'
            print_result(data, args.json)
            return 0
        return demo(args)
    except KeyboardInterrupt:
        print('\nCancelled. No completed result published for this run.', file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2 if isinstance(exc, ValueError) else 1
