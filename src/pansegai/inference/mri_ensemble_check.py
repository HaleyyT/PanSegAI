"""Three-fold MRI probability averaging: technical rehearsal, no accuracy scoring.

Run with python -m pansegai.inference.mri_ensemble_check --help.
The existing single-fold review and general-upload policy are separate.
"""
from pathlib import Path
import argparse
import json
import time
from importlib.metadata import version

import nibabel as nib
import numpy as np

from pansegai.inference.backends import _sha256_file, choose_device
from pansegai.inference.mri import MRIReviewBackend, validate_mri_review_request


def average_probabilities(arrays):
    """Equal-weight binary class probabilities on the same native reader grid."""
    if len(arrays) != 3:
        raise ValueError('Exactly three fold probability arrays are required.')
    shape = arrays[0].shape
    if len(shape) != 4 or shape[0] != 2:
        raise ValueError('Expected two native-grid class probability channels.')
    total = np.zeros(shape, dtype=np.float32)
    for array in arrays:
        if array.shape != shape:
            raise ValueError('Fold probability grids differ.')
        if (not np.isfinite(array).all() or np.any(array < -1e-6)
                or np.any(array > 1 + 1e-6)
                or not np.allclose(array.sum(axis=0), 1, atol=1e-4)):
            raise ValueError('Invalid fold class probabilities.')
        total += array.astype(np.float32) / 3
    return total


def load_members(root):
    members = [MRIReviewBackend(root / f'fold_{fold}')._load_contract()
               for fold in (0, 1, 2)]
    common = ('snapshot_sha256', 'plans_sha256', 'model_dataset_sha256',
              'dataset_sha256', 'preprocessing_contract_sha256',
              'frozen_manifest_sha256', 'target_mapping_version')
    for fold, (contract, _, _) in enumerate(members):
        if contract['fold'] != fold:
            raise ValueError('Ensemble must contain folds 0, 1 and 2 once each.')
        if any(contract[key] != members[0][0][key] for key in common):
            raise ValueError('Ensemble members differ in trained configuration or snapshot.')
    if len({c['checkpoint_final_sha256'] for c, _, _ in members}) != 3:
        raise ValueError('Ensemble checkpoints must be distinct.')
    return members


def check_geometry(path, source):
    saved = nib.load(path)
    if saved.shape != source.shape or not np.allclose(saved.affine, source.affine, atol=1e-5, rtol=0):
        raise ValueError('Prediction did not return to the input NIfTI grid.')
    values = np.asanyarray(saved.dataobj)
    if not set(np.unique(values)).issubset({0, 1}):
        raise ValueError('Prediction is not a binary pancreas mask.')
    return {'shape': list(saved.shape),
            'max_affine_error': float(np.max(np.abs(saved.affine - source.affine))),
            'foreground_voxels': int(np.count_nonzero(values))}


def run_check(*, bundle_root, input_path, case_id, protocol_manifest, output_root,
              device='cpu', disable_tta=False, threads=4):
    if version('nnunetv2') != '2.8.1':
        raise RuntimeError('Requires nnunetv2==2.8.1.')
    if threads < 1:
        raise ValueError('CPU thread count must be positive.')
    device = choose_device(device, allow_mps=False)
    members = load_members(bundle_root)
    matching = [c for c, _, _ in members if case_id in c['review_cases']]
    if len(matching) != 1:
        raise ValueError('Technical rehearsal requires one verified development case with a recorded held-out fold.')
    held_out = matching[0]['fold']
    validate_mri_review_request(input_path=input_path,
        model_root=bundle_root / f'fold_{held_out}',
        protocol_manifest=protocol_manifest, case_id=case_id)
    if output_root.exists():
        raise ValueError('Output already exists; use a fresh output directory.')
    output_root.mkdir(parents=True)
    source = nib.load(input_path)
    started = time.perf_counter()
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    torch.set_num_threads(threads)
    probabilities, records, reader, properties = [], [], None, None
    for contract, _, checkpoint in members:
        fold = contract['fold']
        print(f'Fold {fold}: verified final checkpoint; predicting on {device}', flush=True)
        begin = time.perf_counter()
        predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True,
            use_mirroring=not disable_tta, perform_everything_on_device=device == 'cuda',
            device=torch.device(device), allow_tqdm=False)
        predictor.initialize_from_trained_model_folder(str(checkpoint.parent.parent),
            use_folds=(fold,), checkpoint_name='checkpoint_final.pth')
        if predictor.label_manager.has_regions:
            raise ValueError('Region-based targets are not supported by this binary ensemble.')
        reader = predictor.plans_manager.image_reader_writer_class()
        data, properties = reader.read_images([str(input_path)])
        segmentation, probs = predictor.predict_single_npy_array(data, properties,
            save_or_return_probabilities=True)
        fold_path = output_root / f'fold_{fold}.nii.gz'
        reader.write_seg(segmentation, str(fold_path), properties)
        geometry = check_geometry(fold_path, source)
        np.savez_compressed(output_root / f'fold_{fold}_probabilities.npz', probabilities=probs)
        probabilities.append(probs)
        records.append({'fold': fold, 'checkpoint_sha256': contract['checkpoint_final_sha256'],
            'checkpoint_path': str(checkpoint), 'seconds': time.perf_counter() - begin,
            'input_exposure': 'held_out' if fold == held_out else 'training_case',
            'geometry': geometry, 'mask_sha256': _sha256_file(fold_path)})
        del predictor, data, segmentation
    average = average_probabilities(probabilities)
    mask = average.argmax(axis=0).astype(np.uint8)
    mask_path = output_root / 'ensemble.nii.gz'
    reader.write_seg(mask, str(mask_path), properties)
    geometry = check_geometry(mask_path, source)
    np.savez_compressed(output_root / 'ensemble_probabilities.npz', probabilities=average)
    record = {'scope': 'MRI_THREE_FOLD_TECHNICAL_REHEARSAL_ONLY',
        'release_approved': False, 'accuracy_evaluated': False,
        'accuracy_status': 'Not Evaluated; two folds trained on this development case',
        'case_id': case_id, 'input_sha256': _sha256_file(input_path),
        'combination_rule': 'equal-weight arithmetic mean of native-grid class probabilities; binary argmax, ties background',
        'probability_axis_order': 'trained nnU-Net reader grid (SimpleITK Z,Y,X), class axis first',
        'postprocessing': 'none', 'test_time_augmentation_enabled': not disable_tta,
        'sliding_window_step': 0.5, 'gaussian_blending': True,
        'device': device, 'cpu_threads': threads, 'members': records,
        'snapshot_sha256': members[0][0]['snapshot_sha256'],
        'plans_sha256': members[0][0]['plans_sha256'],
        'software': {p: version(p) for p in ('nnunetv2', 'torch', 'numpy', 'nibabel', 'SimpleITK')},
        'total_seconds': time.perf_counter() - started, 'ensemble_geometry': geometry,
        'ensemble_mask_sha256': _sha256_file(mask_path),
        'runner_sha256': _sha256_file(Path(__file__))}
    (output_root / 'technical_receipt.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f"PASS: three-fold native-grid ensemble in {record['total_seconds']:.1f}s; accuracy Not Evaluated", flush=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle-root', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--review-case-id', required=True)
    p.add_argument('--protocol-manifest', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    p.add_argument('--disable-tta', action='store_true')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    run_check(bundle_root=a.bundle_root, input_path=a.input, case_id=a.review_case_id,
        protocol_manifest=a.protocol_manifest, output_root=a.output_root,
        device=a.device, disable_tta=a.disable_tta, threads=a.threads)


if __name__ == '__main__':
    main()
