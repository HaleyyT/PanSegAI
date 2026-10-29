"""CPU-only client launcher for Ansh's existing sealed CT200/MRI100 adapters."""
from pathlib import Path
import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter

from pansegai.inference.cli_routing import _read_object, PROFILE_KEYS
from pansegai.inference.frozen import is_frozen_bundle, load_binding
from pansegai.inference.io import load_ct_image, load_mri_image
from pansegai.inference.backends import _sha256_file
from pansegai.evaluation.geometry import validate_nifti_geometry


def preflight(config_path: Path) -> dict:
    """Check model readiness only; this is not scientific/client acceptance."""
    config_path = config_path.expanduser().resolve()
    config = _read_object(config_path, limit=65536)
    routes = config.get('routes')
    if type(config.get('schema_version')) is not int or config['schema_version'] != 1 or not isinstance(routes, dict) or set(routes) != {'CT', 'MRI_T2'}:
        raise ValueError('Final client routes must configure both CT and MRI_T2 with schema_version 1.')
    models = {}
    for modality, profile in routes.items():
        if not isinstance(profile, dict) or set(profile) - PROFILE_KEYS:
            raise ValueError('Invalid client route settings.')
        if (profile.get('device', 'cpu') != 'cpu' or profile.get('disable_tta', False) is not False
                or profile.get('inference_strategy', 'single') != 'single' or profile.get('mri_release_policy')):
            raise ValueError('The final client workflow requires CPU, one sealed checkpoint, TTA on and no ensemble/research fallback.')
        for field in ['model_bundle', 'protocol_manifest']:
            if not isinstance(profile.get(field), str) or not profile[field]:
                raise ValueError(f'{modality} requires a non-empty {field} path.')
        path = Path(profile['model_bundle']).expanduser()
        path = path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()
        if not is_frozen_bundle(path):
            raise ValueError(f'{modality} sealed handover is missing at {path}. Obtain Ansh\'s final assets; no model fallback is allowed.')
        contract, _, _ = load_binding(path, check_runtime=True)
        if contract['modality'] != modality or contract['runtime_profile'] != 'cpu':
            raise ValueError('Model modality or installed sealed CPU runtime differs from the selected client route.')
        models[modality] = {key: contract[key] for key in ['fold', 'checkpoint_final_sha256', 'model_freeze_sha256', 'runtime_profile']}
    return {'status': 'MODEL_PREFLIGHT_PASS', 'scope': 'Model files/runtime verified; this is not full client DoD acceptance.', 'models': models}


def offline_environment() -> dict:
    import pansegai.runtime_offline as offline
    env = os.environ.copy()
    env.update(PANSEGAI_OFFLINE='1', PYTHONUTF8='1', PYTHONIOENCODING='utf-8', CUDA_VISIBLE_DEVICES='', nnUNet_compile='false')
    for key,value in [('OMP_NUM_THREADS','2'),('MKL_NUM_THREADS','2'),('PYTHONUNBUFFERED','1')]:
        env.setdefault(key,value)
    env['PYTHONPATH'] = str(Path(offline.__file__).parent) + os.pathsep + env.get('PYTHONPATH', '')
    probe = subprocess.run([sys.executable, '-c', "import os,socket; assert os.environ.get('PANSEGAI_OFFLINE_GUARD_ACTIVE')=='1'; socket.create_connection(('127.0.0.1',9))"], env=env, capture_output=True, text=True)
    if probe.returncode == 0 or 'Python network access is disabled' not in probe.stderr:
        raise ValueError('The Python offline guard could not be verified; inference was not started.')
    return env


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('handover/routes.json'))
    p.add_argument('--interactive', action='store_true', help='Open the current sealed CT/MRI Terminal Studio menu.')
    p.add_argument('--check', action='store_true', help='Verify both sealed models and CPU package profile without inference.')
    p.add_argument('--modality', choices=['CT', 'MRI_T2'])
    p.add_argument('--input', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--reference', type=Path)
    a = p.parse_args(argv)
    try:
        readiness = preflight(a.config)
        if a.check:
            print(json.dumps(readiness, indent=2)); return 0
        if a.interactive:
            from pansegai.cli.client_studio import collect_run
            collect_run(a, readiness)
        if not all([a.modality, a.input, a.out]):
            if not sys.stdin.isatty():
                raise ValueError('Supply --modality CT or MRI_T2, --input and --out for a noninteractive run.')
            if a.modality is None:
                choice = input('Scan type [1 = CT, 2 = MRI T2]: ').strip().upper()
                a.modality = {'1':'CT', 'CT':'CT', '2':'MRI_T2', 'MRI T2':'MRI_T2', 'MRI_T2':'MRI_T2'}.get(choice)
                if a.modality is None:raise ValueError('Choose CT or MRI T2; other MRI sequences are unsupported.')
            if a.input is None:a.input = Path(input('Scan path (.nii or .nii.gz): ').strip().strip('"'))
            if a.out is None:a.out = Path(input('New results folder: ').strip().strip('"'))
            if a.reference is None:
                value = input('Matching reference mask path (Enter to skip): ').strip().strip('"')
                if value:a.reference = Path(value)
        image = (load_ct_image if a.modality == 'CT' else load_mri_image)(a.input)
        if image.header.get_xyzt_units()[0] != 'mm':
            raise ValueError('Client inference requires declared millimetre spatial units; acquisition units are not guessed or rewritten.')
        if a.reference is not None:
            import numpy as np
            reference = load_ct_image(a.reference)
            validate_nifti_geometry(reference, image)
            allowed = [0,1,2] if a.modality == 'CT' else [0,1]
            if not np.isin(np.asanyarray(reference.dataobj), allowed).all():raise ValueError('Unsupported reference labels for the selected modality.')
            units = {volume.header.get_xyzt_units()[0] for volume in [image, reference]} - {'unknown'}
            if len(units)>1:raise ValueError('Scan/reference spatial units conflict.')
        a.input = a.input.expanduser().resolve(); a.out = a.out.expanduser().resolve()
        if a.out.exists():raise ValueError('Choose a new output folder; previous runs are never overwritten.')
        env = offline_environment()
        cli = Path(sys.executable).parent / ('pansegai.exe' if os.name == 'nt' else 'pansegai')
        if not cli.is_file():raise ValueError('The installed pansegai entry point is missing; rerun the pinned environment setup.')
        name = a.input.name; stem = name[:-7] if name.lower().endswith('.nii.gz') else a.input.stem
        adjacent = a.input.with_name(stem+'.json')
        a.out.mkdir(parents=True)
        declaration = adjacent if adjacent.is_file() else a.out/'modality-declaration.json'
        if declaration != adjacent:
            declaration.write_text(json.dumps({'schema_version':1, 'modality':a.modality, 'input_sha256':_sha256_file(a.input)})+'\n', encoding='utf-8')
        command = [str(cli), str(a.input), '--out', str(a.out), '--config', str(a.config.expanduser().resolve()), '--input-metadata', str(declaration), '--modality', a.modality, '--device', 'cpu']
        if a.reference is not None:command += ['--reference', str(a.reference.expanduser().resolve())]
        print(f'Selected {a.modality} on CPU. Modality is declared by acquisition metadata/your selection, not identified from image pixels.', flush=True)
        print('Python network connections are blocked. Disconnect Wi-Fi/Ethernet for the physical offline demonstration.', flush=True)
        started = perf_counter()
        started_utc = datetime.now(timezone.utc).isoformat()
        try:
            code = subprocess.run(command, env=env).returncode
        except KeyboardInterrupt:
            code = 130
        output_error = None
        if code == 0:
            try:
                from pansegai.evaluation.acceptance import verify_saved_run
                metadata_path = a.out/(stem+'_pancreas.json')
                verified = verify_saved_run(metadata_path)
                metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
                expected = readiness['models'][a.modality]['checkpoint_final_sha256']
                if verified['status'] != 'PASS' or metadata.get('resolved_device') != 'cpu' or metadata.get('backend',{}).get('checkpoint_sha256') != expected or metadata.get('network_policy') != 'PYTHON_NETWORK_DENIED':
                    raise ValueError('Saved run differs from the verified CPU model or native grid.')
                for name in ['index.html','static-overlays.html','overlay_axial.png','overlay_coronal.png','overlay_sagittal.png']:
                    if not (a.out/(stem+'_report')/name).is_file():raise ValueError('Expected saved review output is missing: '+name)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                output_error = str(exc);code = 1
                print('Client output verification failed: '+output_error, file=sys.stderr)
        receipt = {'status':'SUCCESS' if code==0 else 'FAILED', 'exit_code':code, 'modality':a.modality, 'device':'cpu',
                   'input_sha256':_sha256_file(a.input), 'elapsed_seconds':perf_counter()-started, 'command':command,
                   'model_preflight':readiness, 'output_verification_error':output_error,
                   'started_utc':started_utc, 'case_id':stem,
                   'checkpoint_sha256':readiness['models'][a.modality]['checkpoint_final_sha256'],
                   'model_freeze_sha256':readiness['models'][a.modality]['model_freeze_sha256'],
                   'scope':'One requested run; source hash does not prove unseen training exposure.'}
        (a.out/'run-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
        with (a.out/'run_registry.csv').open('x',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=['started_utc','case_id','status','exit_code','modality','device','input_sha256','checkpoint_sha256','model_freeze_sha256','elapsed_seconds'])
            writer.writeheader();writer.writerow({key:receipt[key] for key in writer.fieldnames})
        if code == 0 and a.interactive:
            from pansegai.cli.client_studio import show_result
            show_result(metadata, a.out/(stem+'_report'), receipt)
        return code
    except KeyboardInterrupt:
        print('Client run cancelled.', file=sys.stderr); return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'Client run refused: {exc}', file=sys.stderr); return 2


if __name__ == '__main__':
    raise SystemExit(main())
