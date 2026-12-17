"""Release-bound model choices shared by the client console and browser."""
from pathlib import Path
from pansegai.inference import pretrained


def comparator_root(frozen_root):
    # The sealed handover fixes the adjacent comparator location. Never search
    # cwd, download replacement weights, or fall back to another backend.
    return Path(frozen_root).expanduser().resolve().parent / 'totalsegmentator'


def comparator_identity(binding, modality):
    task_ids = binding['task_ids'][modality]
    checkpoints = {name: digest for name, digest in binding['files'].items()
                   if name.endswith('checkpoint_final.pth') and
                   any(name.startswith(f'Dataset{task:03d}_') for task in task_ids)}
    if not checkpoints:
        raise ValueError('The pinned comparator task has no checkpoint components.')
    return {'id': 'totalsegmentator', 'name': 'TotalSegmentator', 'modality': modality,
            'package_version': '2.18.0', 'runtime_profile': 'cpu',
            'task': binding['tasks'][modality], 'task_ids': task_ids,
            'binding_sha256': pretrained.ACCEPTED, 'checkpoint_hashes': checkpoints,
            'strategy': 'UPSTREAM_TASK_COMPONENTS_FOLD0_NO_PROJECT_FOLD_ENSEMBLE',
            'training_exposure': 'UNKNOWN_PRETRAINING_EXPOSURE'}


def load_comparator(frozen_root, modality):
    binding, _ = pretrained.load_binding(comparator_root(frozen_root), modality)
    return comparator_identity(binding, modality)


def comparator_catalog(frozen_root, modality):
    try:
        identity = load_comparator(frozen_root, modality)
        error = None
    except (OSError, ValueError, RuntimeError) as exc:
        identity, error = {}, str(exc)
    return {'id': 'totalsegmentator', 'name': 'TotalSegmentator', 'modality': modality,
            'backend': 'totalsegmentator', 'stage': 'pretrained comparator',
            'target': 'whole pancreas', 'devices': ['cpu'], 'available': error is None,
            'reason': error or 'Pinned offline CPU upstream task; standard resolution, full scan. Training overlap unknown.',
            'binding': identity, 'research_release': True, 'review_only': False,
            'packaged_comparator': True, 'strategies': ['single']}


def verify_comparator(metadata, expected):
    backend, selection = metadata.get('backend', {}), metadata.get('model_selection', {})
    if (backend.get('name') != 'totalsegmentator'
            or backend.get('package_version') != '2.18.0'
            or backend.get('task') != expected['task']
            or backend.get('checkpoint_hashes') != expected['checkpoint_hashes']
            or backend.get('network') != 'DENIED'
            or backend.get('usage_telemetry') is not False
            or selection.get('binding_sha256') != expected['binding_sha256']
            or selection.get('strategy') != expected['strategy']):
        raise ValueError('Saved comparator identity differs from its pinned offline task components.')


def print_identity(model, modality):
    print(f"Model: {model.get('name', 'nnU-Net baseline')} | modality: {modality} | device: cpu", flush=True)
    if model.get('id') == 'totalsegmentator':
        print(f"TotalSegmentator 2.18.0 | task: {model['task']} | upstream components, fold 0; no project fold ensemble", flush=True)
        for name, digest in model['checkpoint_hashes'].items():
            print(f'  {name}: {digest}', flush=True)
    else:
        print(f"Trainer: {model.get('trainer')} | fold: {model['fold']} | epochs: {model.get('planned_training_epochs')} | single checkpoint | TTA on", flush=True)
        print('Checkpoint SHA-256: ' + model['checkpoint_final_sha256'], flush=True)
