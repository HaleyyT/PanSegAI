"""Portable commands for the private single-checkpoint Mac demo release.

Use --assets-dir for the downloaded private assets; source can update independently.
The legacy combined CLIENT_DEMO.py package remains supported.
The same pansegai entry point handles inference, rejection and saved-mask scoring.
"""
from pathlib import Path
import argparse
import os
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['setup', 'check', 'studio', 'mri', 'ct', 'reject', 'score', 'replay', 'replay-ensemble', 'verify-case'])
    parser.add_argument('--release', '--assets-dir', dest='release', type=Path, default=Path(__file__).resolve().parent, help='Private asset folder containing handover/, demo materials and the wheel cache.')
    parser.add_argument('--source', type=Path, help='Current software checkout; auto-detected when run from scripts/client_demo/.')
    parser.add_argument('--python', type=Path, help='An already verified client environment; normally auto-detected.')
    parser.add_argument('--out', type=Path, help='New output folder, or a new JSON file for score.')
    parser.add_argument('--prediction', type=Path, help='Saved mask to score; no inference is run by score.')
    parser.add_argument('--case', choices=['mri', 'ct'], default='mri')
    parser.add_argument('--dry-run', action='store_true', help='Show the exact command without running it.')
    args = parser.parse_args(argv)
    root = args.release.expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    source = (args.source or (checkout if (checkout / 'pyproject.toml').is_file() else root / 'source')).expanduser().resolve()
    if not (root / 'handover').is_dir() or not (source / 'pyproject.toml').is_file():
        parser.error('Choose the private asset folder with --assets-dir and the current software checkout with --source. The legacy combined source/ and handover/ layout also works.')
    python = args.python or source / '.venv-client' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    # Resolving the venv's python symlink selects the base interpreter and loses
    # its installed packages. Keep the virtual-environment invocation path.
    python = python.expanduser().absolute()
    cli = python.with_name('pansegai.exe' if os.name == 'nt' else 'pansegai')
    env = os.environ.copy()
    env.update(PANSEGAI_OFFLINE='1', PANSEGAI_ROUTES_CONFIG=str(root / 'handover/routes.json'),
               PYTHONPATH=str(source / 'src/pansegai/runtime_offline'), CUDA_VISIBLE_DEVICES='',
               nnUNet_compile='false', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    if args.action == 'setup':
        if sys.version_info[:2] != (3, 11):
            parser.error('Run setup with Python 3.11, for example python3.11 CLIENT_DEMO.py setup.')
        # Setup does not inherit the inference-only network guard; all dependencies come from the verified cache.
        env.pop('PYTHONPATH', None)
        env.pop('PANSEGAI_OFFLINE', None)
        command = [sys.executable, str(source / 'scripts/client_demo/setup_client.py'), '--comparators',
                   '--venv', str(python.parent.parent), '--wheelhouse', str(root / 'wheelhouse')]
    elif args.action == 'check':
        command = [str(python), str(source / 'scripts/client_demo/verify_models.py'), '--handover',
                   str(root / 'handover'), '--comparators']
    elif args.action == 'studio':
        command = [str(python), '-m', 'pansegai.cli.main', 'client-studio',
                   '--config', str(root / 'handover/routes.json')]
    else:
        if args.out is None:
            parser.error('Choose a new --out path; existing results are preserved.')
        output = args.out.expanduser().resolve()
        if output.exists():
            parser.error('Output already exists. Choose a new --out path; no results are overwritten.')
        if args.action in {'mri', 'ct'}:
            folder = root / ('demo_mri_replay' if args.action == 'mri' else 'handover/validation/ct')
            command = [str(cli), str(folder / 'scan.nii.gz'), '--out', str(output), '--reference', str(folder / 'reference.nii.gz')]
            print('CPU only; full frozen recipe. MRI is the predeclared AHN_0002 demonstration replay.' if args.action == 'mri'
                  else 'CT validation rehearsal took about77minutes on this Mac. Use the saved-result replay in the45minute demo.', flush=True)
        elif args.action == 'reject':
            command = [str(cli), str(root / 'demo_materials/reject_uncertain_modality.nii.gz'), '--out', str(output)]
            print('Synthetic uncertain-modality input: expected exit2, clear error, no prediction.', flush=True)
        elif args.action == 'score':
            if args.prediction is None:
                parser.error('score needs --prediction pointing to the saved mask.')
            reference = root / ('demo_mri_replay/reference.nii.gz' if args.case == 'mri' else 'handover/validation/ct/reference.nii.gz')
            command = [str(cli), 'evaluate-case', '--prediction', str(args.prediction.expanduser().resolve()),
                       '--reference', str(reference), '--target', 'mri_pancreas' if args.case == 'mri' else 'ct_union', '--output', str(output)]
        elif args.action == 'verify-case':
            if args.prediction is None:
                parser.error('verify-case needs --prediction pointing to the saved mask.')
            command = [str(python), str(source / 'scripts/client_demo/verify_demo_case.py'), '--release', str(root), '--prediction', str(args.prediction.resolve()), '--output', str(output)]
        elif args.action == 'replay-ensemble':
            command = [str(python), str(source / 'scripts/client_demo/replay_row.py'), '--bundle', str(root / 'demo_materials/ensemble76_replay'), '--out', str(output)]
            print('Rescores the original76-case THREE-FOLD ENSEMBLE row. This is not inference by the delivered single fold.', flush=True)
        else:
            command = [str(python), str(source / 'scripts/client_demo/replay_validation.py'), '--handover',
                       str(root / 'handover'), '--out', str(output)]
            print('Replays the100-case MRI fold1 DEVELOPMENT VALIDATION row from saved masks; no inference.', flush=True)
    print('Command:', ' '.join(repr(item) for item in command), flush=True)
    if args.dry_run:
        return 0
    if args.action != 'setup' and not python.is_file():
        parser.error('Client environment not found. Run setup first, or use --python for a verified environment.')
    return subprocess.run(command, cwd=source, env=env).returncode


if __name__ == '__main__':
    raise SystemExit(main())
