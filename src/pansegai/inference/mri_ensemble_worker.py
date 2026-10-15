"""Cancellable three-fold MRI inference worker; does not read reference masks."""
from pathlib import Path
import argparse
import json
import time
from importlib.metadata import version

import numpy as np
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

from pansegai.inference.io import load_mri_image
from pansegai.inference.mri_release import load_release_policy
from pansegai.inference.mri_ensemble_check import load_members, average_probabilities, check_geometry


def main():
    p = argparse.ArgumentParser()
    p.add_argument('work', type=Path)
    p.add_argument('bundle_root', type=Path)
    p.add_argument('policy', type=Path)
    p.add_argument('device', choices=['cpu', 'cuda'])
    p.add_argument('--disable-tta', action='store_true')
    a = p.parse_args()
    if version('nnunetv2') != '2.8.1':
        raise RuntimeError('MRI ensemble requires nnunetv2==2.8.1.')
    load_release_policy(a.policy, a.bundle_root)
    image = load_mri_image(a.work/'image.nii.gz')
    torch.set_num_threads(4)
    probabilities, members = [], []
    for contract, _, checkpoint in load_members(a.bundle_root.parent):
        started = time.perf_counter()
        predictor = nnUNetPredictor(tile_step_size=.5, use_gaussian=True,
            use_mirroring=not a.disable_tta, perform_everything_on_device=a.device=='cuda',
            device=torch.device(a.device), allow_tqdm=False)
        predictor.initialize_from_trained_model_folder(str(checkpoint.parent.parent),
            use_folds=(contract['fold'],), checkpoint_name='checkpoint_final.pth')
        reader = predictor.plans_manager.image_reader_writer_class()
        data, properties = reader.read_images([str(a.work/'image.nii.gz')])
        _, probs = predictor.predict_single_npy_array(data, properties, save_or_return_probabilities=True)
        probabilities.append(probs)
        members.append({'fold':contract['fold'], 'checkpoint_sha256':contract['checkpoint_final_sha256'],
            'seconds':time.perf_counter()-started})
        del predictor, data
    mean = average_probabilities(probabilities)
    reader.write_seg(mean.argmax(axis=0).astype(np.uint8), str(a.work/'mask.nii.gz'), properties)
    geometry = check_geometry(a.work/'mask.nii.gz', image)
    record = {'name':'nnunetv2', 'modality':'MRI_T2', 'fold':None,
        'folds':[0,1,2], 'members':members,
        'combination_rule':'equal_weight_native_grid_probability_mean',
        'checkpoint_sha256':None, 'plans_sha256':contract['plans_sha256'],
        'test_time_augmentation_enabled':not a.disable_tta,
        'sliding_window_step':.5, 'gaussian_blending':True, 'postprocessing':'none',
        'normalization':'trained ZScoreNormalization', 'geometry':geometry,
        'nnunet_version':version('nnunetv2'), 'torch_version':version('torch'),
        'requested_device':a.device, 'cpu_threads':4}
    (a.work/'backend.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__ == '__main__':
    main()
