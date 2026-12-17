"""The same per-run evidence contract for direct and guided CPU inference."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

FIELDS = ['started_utc', 'case_id', 'status', 'exit_code', 'modality', 'device',
          'input_sha256', 'checkpoint_sha256', 'model_freeze_sha256', 'elapsed_seconds']


def validate_request(input_path, modality, reference_path=None):
    """Identical input guards for both interfaces; never infer or repair units."""
    import numpy as np
    from pansegai.inference.io import load_ct_image, load_mri_image
    from pansegai.evaluation.geometry import validate_nifti_geometry
    image = (load_ct_image if modality == 'CT' else load_mri_image)(input_path)
    if image.header.get_xyzt_units()[0] != 'mm':
        raise ValueError('Client inference requires declared millimetre spatial units; acquisition units are not guessed or rewritten.')
    if reference_path is not None:
        reference = load_ct_image(reference_path)
        validate_nifti_geometry(reference,image)
        if not np.isin(np.asanyarray(reference.dataobj), [0,1,2] if modality=='CT' else [0,1]).all():
            raise ValueError('Unsupported reference labels for the selected modality.')
        units = {volume.header.get_xyzt_units()[0] for volume in [image,reference]} - {'unknown'}
        if len(units)>1:
            raise ValueError('Scan/reference spatial units conflict.')


def stem(path):
    name = Path(path).name
    return name[:-7] if name.lower().endswith('.nii.gz') else Path(name).stem


def verify_output(folder, case, model, modality):
    from pansegai.evaluation.acceptance import verify_saved_run, digest
    metadata_path = folder / (case + '_pancreas.json')
    verified = verify_saved_run(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if (verified['status'] != 'PASS' or metadata.get('resolved_device') != 'cpu'
            or metadata.get('modality') != modality
            or metadata.get('network_policy') != 'PYTHON_NETWORK_DENIED'):
        raise ValueError('Saved run differs from the verified CPU model or native grid.')
    if model.get('id') == 'totalsegmentator':
        from pansegai.inference.client_models import verify_comparator
        verify_comparator(metadata, model)
    elif (metadata.get('backend', {}).get('checkpoint_sha256') != model['checkpoint_final_sha256']
          or metadata.get('model_selection', {}).get('model_freeze_sha256') != model['model_freeze_sha256']):
        raise ValueError('Saved run differs from the verified checkpoint or model freeze.')
    for name in ['index.html', 'static-overlays.html', 'overlay_axial.png', 'overlay_coronal.png', 'overlay_sagittal.png']:
        path = folder / (case + '_report') / name
        if not path.is_file() or path.is_symlink():
            raise ValueError('Expected saved review output is missing: ' + name)
    return metadata, {'verification': verified, 'metadata_sha256': digest(metadata_path),
                      'mask_sha256': metadata['output']['sha256']}


def receipt(*, code, modality, input_path, started_utc, seconds, command, readiness,
            output_error=None, evidence=None, interface):
    from pansegai.evaluation.acceptance import digest
    model = readiness['models'][modality]
    return {'schema_version': 1, 'status': 'SUCCESS' if code == 0 else 'FAILED',
        'exit_code': code, 'modality': modality, 'device': 'cpu', 'case_id': stem(input_path),
        'input_sha256': digest(input_path), 'checkpoint_sha256': model.get('checkpoint_final_sha256'),
        'model_freeze_sha256': model.get('model_freeze_sha256'),
        'model_id': model.get('id', 'nnunet'), 'model_identity': model, 'started_utc': started_utc,
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': seconds,
        'command': [str(a) for a in command], 'interface': interface,
        'model_preflight': readiness, 'output_verification_error': output_error,
        'evidence': evidence or {},
        'scope': 'One requested CPU run; success requires saved-file verification. Not clinical approval, unseen-case proof or full client sign-off.'}


def publish(folder, record):
    """Publish JSON last; a CSV alone is not a completed successful receipt.

    Exclusive creation preserves earlier records and rejects symlinks/races.
    Serialization is checked before either file is created.
    """
    encoded = json.dumps(record, indent=2, allow_nan=False) + '\n'
    for name in ['run_registry.csv', 'run-receipt.json']:
        path = folder / name
        if path.exists() or path.is_symlink():
            raise ValueError('Run records already exist; previous evidence is never overwritten.')
    with (folder / 'run_registry.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow({key: record[key] for key in FIELDS})
    with (folder / 'run-receipt.json').open('x', encoding='utf-8') as stream:
        stream.write(encoded)
