"""Explicit configured CLI routing; image values and filenames never select modality."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from pansegai.inference.backends import _sha256_file

MODALITIES = {'CT', 'MRI_T2'}
PROFILE_KEYS = {'model_bundle', 'protocol_manifest', 'mri_release_policy', 'device',
                'disable_tta', 'preprocessing_workers', 'export_workers', 'inference_strategy'}


def _read_object(path: Path, *, limit: int) -> dict:
    if path.stat().st_size > limit:
        raise ValueError(f'Configuration or metadata file is too large: {path.name}')
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key in {path.name}: {key}')
            result[key] = value
        return result
    value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_keys)
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object: {path.name}')
    return value


def configure_inference(arguments) -> None:
    """Apply an opt-in routes file to the existing validated inference command.

    Metadata is an image-bound declaration, not a measurement or sequence
    classifier. Legacy unconfigured CT commands retain their documented default.
    """
    config_value = arguments.config or os.environ.get('PANSEGAI_ROUTES_CONFIG')
    explicit = getattr(arguments, '_provided_options', set())
    modality = arguments.modality
    if not config_value and modality != 'auto' and arguments.input_metadata is None:
        arguments.modality = modality or 'CT'
        return

    metadata_path = arguments.input_metadata
    if metadata_path is None and (modality is None or modality == 'auto'):
        name = arguments.input.name
        stem = name[:-7] if name.lower().endswith('.nii.gz') else Path(name).stem
        metadata_path = arguments.input.with_name(stem + '.json')
    declaration = None
    if metadata_path is not None:
        metadata_path = metadata_path.expanduser().resolve()
        if not metadata_path.is_file():
            raise ValueError('Modality is uncertain. Supply an image-bound scan.json '
                             'or explicitly declare --modality CT or MRI_T2. '
                             'MRI_T2 declaration does not establish sequence authenticity.')
        metadata = _read_object(metadata_path, limit=16384)
        if (type(metadata.get('schema_version')) is not int or metadata.get('schema_version') != 1 or metadata.get('modality') not in MODALITIES
                or not isinstance(metadata.get('input_sha256'), str)
                or not re.fullmatch('[0-9a-f]{64}', metadata['input_sha256'])):
            raise ValueError('Input metadata requires schema_version 1, modality CT/MRI_T2 '
                             'and a lowercase 64-character input_sha256.')
        if metadata['input_sha256'] != _sha256_file(arguments.input.expanduser().resolve()):
            raise ValueError('Input metadata SHA-256 does not match this image; routing refused.')
        if modality not in {None, 'auto', metadata['modality']}:
            raise ValueError('Explicit modality conflicts with the image-bound declaration.')
        modality = metadata['modality']
        declaration = {'source': 'IMAGE_BOUND_USER_DECLARATION', 'modality': modality,
                       'path': str(metadata_path), 'sha256': _sha256_file(metadata_path),
                       'input_sha256': metadata['input_sha256'],
                       'sequence_authenticity_verified': False}
    if modality not in MODALITIES:
        raise ValueError('Modality is uncertain; no image or filename heuristic is used.')
    arguments.modality = modality
    if not config_value:
        arguments._modality_declaration = declaration
        return

    config_path = Path(config_value).expanduser().resolve()
    config = _read_object(config_path, limit=65536)
    routes = config.get('routes')
    if (type(config.get('schema_version')) is not int or config.get('schema_version') != 1 or not isinstance(routes, dict) or not routes
            or not set(routes) <= MODALITIES):
        raise ValueError('Routing config requires schema_version 1 and explicit CT/MRI_T2 routes.')
    if config.get('default_modality', next(iter(routes))) not in routes:
        raise ValueError('Default modality must have a configured route; it never identifies an input.')
    for key, profile in routes.items():
        if (not isinstance(profile, dict) or set(profile) - PROFILE_KEYS
                or not {'model_bundle', 'protocol_manifest'} <= set(profile)):
            raise ValueError('Each route requires model_bundle/protocol_manifest and known settings only.')
        if key == 'CT' and profile.get('mri_release_policy'):
            raise ValueError('CT route cannot use an MRI policy.')
        if profile.get('device', 'cpu') not in ({'cpu','cuda','auto'} if key == 'MRI_T2' else {'cpu','cuda','auto','mps'}):
            raise ValueError('Unsupported route device.')
        for field in ('preprocessing_workers', 'export_workers'):
            if field in profile and (type(profile[field]) is not int or profile[field] < 1):
                raise ValueError('Worker counts must be positive integers.')
        if 'disable_tta' in profile and type(profile['disable_tta']) is not bool:
            raise ValueError('disable_tta must be true or false.')
    if modality not in routes:
        raise ValueError(f'No configured {modality} route; no fallback is permitted.')
    profile = routes[modality]
    strategy = profile.get('inference_strategy', 'single')
    if strategy not in {'single', 'ensemble'} or (modality != 'MRI_T2' and strategy != 'single'):
        raise ValueError('Only MRI_T2 supports a configured three-fold ensemble.')
    if '--inference-strategy' in explicit and arguments.inference_strategy != strategy:
        raise ValueError('Explicit inference strategy conflicts with the configured recipe.')
    arguments.inference_strategy = strategy
    for field in ('model_bundle', 'protocol_manifest', 'mri_release_policy'):
        value = profile.get(field)
        if value is None:
            continue
        if not isinstance(value, str) or not value:
            raise ValueError(f'Route {field} must be a nonempty path.')
        path = Path(value).expanduser()
        path = (path if path.is_absolute() else config_path.parent / path).resolve()
        current = getattr(arguments, field)
        if current is not None and current.expanduser().resolve() != path:
            raise ValueError(f'Explicit {field} conflicts with the configured route.')
        setattr(arguments, field, path)
    from pansegai.inference.frozen import is_frozen_bundle
    frozen = is_frozen_bundle(arguments.model_bundle)
    requested_comparator = arguments.model == 'totalsegmentator' or arguments.backend == 'totalsegmentator'
    if frozen and requested_comparator:
        if arguments.model not in {None, 'totalsegmentator'} or arguments.backend not in {None, 'totalsegmentator'}:
            raise ValueError('--model and --backend select different models.')
        from pansegai.inference.client_models import comparator_root
        arguments.model_bundle = comparator_root(arguments.model_bundle)
        if not (arguments.model_bundle / 'pretrained_model.json').is_file():
            raise ValueError('Pinned comparator assets are missing; no fallback or download is permitted.')
        frozen = False
    from pansegai.inference.pretrained import is_pretrained_bundle
    pretrained = is_pretrained_bundle(arguments.model_bundle)
    if modality == 'MRI_T2' and not profile.get('mri_release_policy') and not (frozen or pretrained):
        raise ValueError('Configured MRI CLI inference requires a verified MRI research release policy or frozen bundle.')
    tta_off = profile.get('disable_tta', False if frozen or pretrained else modality == 'MRI_T2')
    if frozen and strategy != 'single':
        raise ValueError('The frozen recipe requires a single checkpoint strategy.')
    if frozen and tta_off:
        raise ValueError('The frozen recipe requires TTA enabled.')
    if (arguments.disable_tta and not tta_off) or (arguments.enable_tta and tta_off):
        raise ValueError('Explicit TTA option conflicts with the configured route.')
    arguments.disable_tta = tta_off
    arguments.enable_tta = modality == 'MRI_T2' and not tta_off
    if '--device' not in explicit:
        arguments.device = profile.get('device', 'cpu')
    for field in ('preprocessing_workers', 'export_workers'):
        flag = '--' + field.replace('_', '-')
        if flag not in explicit:
            setattr(arguments, field, profile.get(field, 1))
    if arguments.model is None and arguments.backend is None:
        arguments.model = 'totalsegmentator' if pretrained else 'nnunet'
    arguments._routed_run = True
    arguments._modality_declaration = declaration or {
        'source': 'EXPLICIT_CLI_DECLARATION', 'modality': modality,
        'sequence_authenticity_verified': False}
    arguments._routing_identity = {'config_path': str(config_path),
        'config_sha256': _sha256_file(config_path), 'modality': modality,
        'disable_tta': tta_off, 'fallback_allowed': False}
