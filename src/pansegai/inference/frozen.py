"""Bindings for the preselected, sealed CT200 and MRI100 inference recipes."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import subprocess
import sys

import nibabel as nib
import numpy as np

from .backends import BackendResult, _sha256_file

ACCEPTED = {
    'CT': ('nnunet_reference_ct_single', '57976d076b77d33a70834e2bbd6ba8138263e7fe7194af4a86c2036336dc24a1'),
    'MRI_T2': ('nnunet_reference_mri_single', '25f410ff0565b7ec9fd3c489eb9b4317d1a1194401772852aff018308e4d4d71'),
}

# Retain Ansh's earlier exact seals. The new delivery seals bind the same
# selected checkpoints, validation evidence and an explicit local CPU profile.
LEGACY_ACCEPTED = {
    'CT': '222993b3a7ca4200d0e61a2fc47ec1a45fd862c2fbfd3749e441ca0bdbe9e047',
    'MRI_T2': '3fe6e43422b23acb826007a505ac9b191b8cd4b317d78e2f9d0eccb7af10be65',
}


def is_frozen_bundle(root):
    return root is not None and (Path(root) / 'frozen_model.json').is_file()


def load_binding(root, *, check_runtime=False):
    try:
        return _load_binding(root, check_runtime=check_runtime)
    except (KeyError, TypeError, AttributeError, IndexError, StopIteration) as exc:
        raise ValueError('Malformed frozen model binding or recipe; inference refused.') from exc


def _load_binding(root, *, check_runtime=False):
    root = Path(root).expanduser().resolve()
    binding = json.loads((root / 'frozen_model.json').read_text())
    modality = binding.get('modality')
    if modality not in ACCEPTED or type(binding.get('schema_version')) is not int or binding.get('schema_version') != 1:
        raise ValueError('Unknown frozen model binding.')
    model_id, digest = ACCEPTED[modality]
    freeze_path = root / 'model_freeze.json'
    actual_digest = _sha256_file(freeze_path)
    if actual_digest not in {digest, LEGACY_ACCEPTED[modality]}:
        raise ValueError('Model freeze differs from the preselected release.')
    digest = actual_digest
    freeze = json.loads(freeze_path.read_text())
    if freeze.get('status') != 'FROZEN':
        raise ValueError('Model recipe is not frozen.')
    matches = [m for m in freeze['models'] if m['model_id'] == model_id]
    if len(matches) != 1:
        raise ValueError('Frozen model identity is ambiguous.')
    model = matches[0]
    if (model['folds'] != [0 if modality == 'CT' else 1] or model['checkpoint_name'] != 'checkpoint_final.pth'
            or model['postprocessing'] != 'NONE'
            or model['inference'] != {'probability_ensemble': 'NONE_SINGLE_CHECKPOINT',
                                      'tile_step_size': 0.5, 'use_mirroring': True}):
        raise ValueError('Unsupported frozen inference recipe.')
    canonical = Path(model['model_folder']).parent
    for asset in model['artifacts']:
        relative = Path(asset['path']).relative_to(canonical)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or _sha256_file(path) != asset['sha256']:
            raise ValueError('Frozen model artifact is missing or changed: ' + str(relative))
    profiles = model['runtime_profiles']
    if set(profiles) != {'cpu', 'cuda'}:
        raise ValueError('Both sealed device runtime profiles are required.')
    observed = {}
    for name in {name for profile in profiles.values() for name in profile}:
        try:
            observed[name] = version(name)
        except PackageNotFoundError:
            observed[name] = None
    matches = [name for name, profile in profiles.items()
               if all(observed[key] == expected for key, expected in profile.items())]
    if check_runtime and len(matches) != 1:
        raise ValueError('Frozen runtime requires one exact sealed CPU or CUDA package profile.')
    runtime_profile = matches[0] if len(matches) == 1 else None
    package_versions = profiles[runtime_profile] if runtime_profile else model['package_versions']
    hashes = {str(f): next(a['sha256'] for a in model['artifacts']
                          if a['path'].endswith(f'/fold_{f}/checkpoint_final.pth')) for f in model['folds']}
    contract = {'modality': modality, 'fold': model['folds'][0], 'folds': model['folds'],
                'trainer': 'nnUNetTrainer_PanSegAIBudget200' if modality == 'CT' else 'nnUNetTrainer_100epochs',
                'planned_training_epochs': 200 if modality == 'CT' else 100,
                'target_mapping_version': model['target_version'],
                'target_mapping': {'0': 0, '1': 1, **({'2': 1} if modality == 'CT' else {})},
                'checkpoint_final_sha256': hashes[str(model['folds'][0])], 'member_checkpoint_sha256': hashes,
                'model_freeze_sha256': digest,
                'model_spec_sha256': hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest(),
                'runtime_profile': runtime_profile, 'package_versions': package_versions,
                'runtime_profiles': profiles,
                'runtime_profiles_sha256': hashlib.sha256(json.dumps(profiles, sort_keys=True).encode()).hexdigest(),
                'inference_strategy': 'single', 'fixed_recipe': True}
    return contract, model, root


def frozen_catalog(contract, *, modality, error=None):
    available = bool(contract) and contract.get('modality') == modality and error is None
    return [{'id': 'nnunet', 'name': 'nnU-Net', 'modality': modality, 'backend': 'nnunetv2',
             'devices': ('cpu', 'cuda'), 'stage': 'frozen', 'target': 'whole pancreas',
             'available': available, 'reason': error or 'Selected single checkpoint; TTA on; no postprocessing.',
             'binding': contract, 'research_release': True, 'review_only': False,
             'frozen_recipe': True, 'strategies': ['single']}]


@dataclass(frozen=True)
class FrozenBackend:
    bundle_root: Path
    disable_tta: bool = False
    cancellation: object | None = None
    preprocessing_workers: int = 1
    export_workers: int = 1
    demo_case_id: str | None = None

    def _load_contract(self):
        if self.disable_tta:
            raise ValueError('TTA is enabled in the frozen recipe; disabling it would change the model.')
        contract, model, root = load_binding(self.bundle_root)
        return contract, root, root / f"project_model/fold_{contract['fold']}/checkpoint_final.pth"

    def predict(self, image, *, device):
        if image.header.get_xyzt_units()[0] != 'mm':
            raise ValueError('Frozen inference requires declared millimetre spatial units; acquisition units are not guessed or rewritten.')
        self._load_contract()
        contract, model, root = load_binding(self.bundle_root, check_runtime=True)
        if device not in {'cpu', 'cuda'}:
            raise ValueError('Frozen inference supports CPU or CUDA only.')
        with TemporaryDirectory(prefix='pansegai-frozen-') as directory:
            work = Path(directory)
            nib.save(image, work / 'image.nii.gz')
            argv = [sys.executable, '-m', 'pansegai.inference.frozen_worker',
                    str(root), str(work), device]
            env = {**os.environ, 'nnUNet_compile': 'false', 'HF_HUB_OFFLINE': '1',
                   'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
            from .cancellation import RunCancellation
            control = self.cancellation or RunCancellation()
            try:
                result = control.run(argv, env=env)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError('Frozen inference failed: ' + (exc.stderr or exc.stdout or str(exc))[-3000:]) from exc
            if result.returncode:
                raise RuntimeError('Frozen inference failed: ' + (result.stderr or result.stdout)[-3000:])
            control.check()
            saved = nib.load(work / 'prediction.nii.gz')
            mask = saved.__class__(np.asanyarray(saved.dataobj).copy(), saved.affine.copy(), saved.header.copy())
            provenance = json.loads((work / 'backend.json').read_text())
        return BackendResult(mask, provenance, frozenset({0, 1}))


def run_frozen_cli(arguments):
    from .runner import run_inference
    from .demo import render_demo_views, prediction_metrics, map_reference_labels, live_binary_metrics
    from .backends import choose_device
    if arguments.model not in {None, 'nnunet'} or arguments.backend not in {None, 'nnunetv2'}:
        raise ValueError('The frozen route selects the recorded nnU-Net checkpoint.')
    if arguments.disable_tta or arguments.fast or arguments.mri_review or arguments.mri_release_policy:
        raise ValueError('An option conflicts with the frozen inference recipe.')
    if '--inference-strategy' in arguments._provided_options and arguments.inference_strategy != 'single':
        raise ValueError('The frozen inference strategy is single.')
    if arguments.reference is not None and arguments.overlay_dir is None:
        raise ValueError('--reference requires --overlay-dir to generate comparison metrics and a review report.')
    contract, _, _ = load_binding(arguments.model_bundle, check_runtime=True)
    if arguments.modality != contract['modality']:
        raise ValueError('Declared modality differs from the frozen model binding.')
    from pansegai.inference.client_models import print_identity
    print_identity(contract, arguments.modality)
    device = choose_device(arguments.device, allow_mps=False)
    backend = FrozenBackend(arguments.model_bundle)
    declaration = getattr(arguments, '_modality_declaration', {}) or {}
    print(f"Resolved modality: {arguments.modality} (" + ('image-bound metadata' if declaration else 'explicit user declaration') + '; image intensities do not establish modality or sequence).', flush=True)
    print(f"Device: {device}; checkpoint SHA-256: {contract['checkpoint_final_sha256']}", flush=True)
    from pansegai.cli.progress import emit
    emit(1, 'complete')
    emit(2, 'start')
    artifacts = run_inference(arguments.input, arguments.output, backend=backend, device=device,
                              overwrite=arguments.overwrite, modality=arguments.modality,
                              expected_input_sha256=declaration.get('input_sha256'))
    emit(2, 'complete')
    emit(3, 'start')
    metadata = artifacts.metadata
    metadata['model_selection'] = {'id': 'nnunet', 'name': 'nnU-Net', **contract}
    metadata['modality_declaration'] = declaration
    metadata['requested_device'] = arguments.device
    metadata['resolved_device'] = device
    if getattr(arguments, '_routed_run', False):
        metadata['routing'] = arguments._routing_identity
    metadata['upload_context'] = {'mode': 'general', 'training_exposure': 'UNVERIFIED_TRAINING_EXPOSURE',
                                  'modality': arguments.modality, 'source_identity': 'USER_SUPPLIED'}
    metadata['prediction_measurements'] = prediction_metrics(artifacts.mask_path)
    metadata['comparison_status'] = 'REFERENCE_REPORT_REQUESTED' if arguments.reference else 'NOT_EVALUATED_NO_REFERENCE'
    artifacts.metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    overlay = arguments.overlay_dir
    if overlay is None and getattr(arguments, 'output_dir', None) is not None:
        overlay = arguments.output_dir / 'report'
    if overlay is not None:
        mapped = None
        if arguments.reference is not None:
            with TemporaryDirectory(prefix='pansegai-frozen-reference-') as temporary:
                mapped = map_reference_labels(reference_path=arguments.reference, image_path=arguments.input,
                    target_mapping=contract['target_mapping'], output_path=Path(temporary)/'reference.nii.gz')
                render_demo_views(image_path=arguments.input, prediction_path=artifacts.mask_path,
                    reference_path=mapped, output_dir=overlay, title='PanSegAI selected checkpoint',
                    target_name=contract['target_mapping_version'], label_names={1:'whole pancreas'},
                    run_metadata_path=artifacts.metadata_path, offline_navigation=True)
                metrics = live_binary_metrics(artifacts.mask_path,mapped)
                (overlay/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
                metadata.update(comparison_status='EVALUATED', comparison_metrics=metrics)
                artifacts.metadata_path.write_text(json.dumps(metadata, indent=2)+'\n')
        else:
            render_demo_views(image_path=arguments.input, prediction_path=artifacts.mask_path,
                reference_path=None, output_dir=overlay, title='PanSegAI selected checkpoint',
                target_name=contract['target_mapping_version'], label_names={1:'whole pancreas'},
                run_metadata_path=artifacts.metadata_path, offline_navigation=True)
    print(f"Frozen {arguments.modality} fold {contract['fold']} on {device}: {artifacts.mask_path}")
    print(f'Checkpoint identities and native geometry: {artifacts.metadata_path}')
    if overlay is not None:
        from pansegai.cli.report_links import print_review_links
        print_review_links(overlay)
    print(f"Runtime through mask/metadata: {metadata['runtime_seconds']['total_until_metadata']:.3f} seconds")
    print(f"Predicted pancreas volume: {metadata['prediction_measurements']['prediction_volume_ml']:.2f} mL")
    if arguments.reference is None:
        print('Comparison metrics: Not evaluated (no reference supplied).')
    return 0
