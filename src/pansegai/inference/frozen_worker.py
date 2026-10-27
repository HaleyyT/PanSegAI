"""One isolated, offline inference process using the selected final checkpoint."""
from pathlib import Path
import json
import os
import shutil
import socket
import sys

from .frozen import load_binding


def main(argv=None):
    bundle, work, device = (sys.argv[1:] if argv is None else argv)
    contract, model, root = load_binding(bundle, check_runtime=True)
    work = Path(work)
    if device not in {'cpu', 'cuda'}:
        raise ValueError('CPU or CUDA required.')
    connect = socket.socket.connect
    def offline(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in ('localhost','127.0.0.1','::1'):
            raise RuntimeError('External network is disabled during frozen inference.')
        return connect(sock, address)
    socket.socket.connect = offline
    os.environ['nnUNet_compile'] = 'false'
    import torch
    import nnunetv2
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback.')
    if contract['modality'] == 'CT':
        trainer = Path(nnunetv2.__file__).parent / 'training/nnUNetTrainer/pansegai_frozen_budget.py'
        source = root / 'budget_trainers.py'
        if trainer.exists() and trainer.read_bytes() != source.read_bytes():
            raise ValueError('Conflicting installed project trainer; use a clean environment.')
        if not trainer.exists():
            shutil.copyfile(source, trainer)
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    inputs = work/'input'; outputs = work/'output'
    inputs.mkdir(); outputs.mkdir()
    import nibabel as nib
    image = nib.load(work/'image.nii.gz')
    ending = json.loads((root/'project_model/dataset.json').read_text())['file_ending']
    if ending not in {'.nii', '.nii.gz'}:
        raise ValueError('Unsupported frozen file ending.')
    nib.save(image, inputs/('case_0000'+ending))
    torch.set_num_threads(2)
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
        perform_everything_on_device=device=='cuda', device=torch.device(device),
        verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(root/'project_model'),
        use_folds=tuple(contract['folds']), checkpoint_name='checkpoint_final.pth')
    if device == 'cpu':
        predictor.predict_from_files_sequential(str(inputs), str(outputs),
            save_probabilities=False, overwrite=True)
    else:
        predictor.predict_from_files(str(inputs), str(outputs), save_probabilities=False,
            overwrite=True, num_processes_preprocessing=1, num_processes_segmentation_export=1)
    shutil.copyfile(outputs/('case'+ending), work/'prediction.nii.gz') if ending=='.nii.gz' else nib.save(nib.load(outputs/('case'+ending)),work/'prediction.nii.gz')
    (work/'backend.json').write_text(json.dumps({'name':'nnunetv2', 'model':model['model_id'],
        'modality':contract['modality'], 'fold':contract['fold'], 'folds':contract['folds'], 'inference_strategy':'single',
        'checkpoint_sha256':contract['checkpoint_final_sha256'],
        'member_checkpoint_sha256':contract['member_checkpoint_sha256'],
        'model_freeze_sha256':contract['model_freeze_sha256'],
        'model_spec_sha256':contract['model_spec_sha256'], 'package_versions':contract['package_versions'],
        'runtime_profile':contract['runtime_profile'], 'runtime_profiles':contract['runtime_profiles'],
        'runtime_profiles_sha256':contract['runtime_profiles_sha256'],
        'target_mapping':contract['target_mapping'], 'target_mapping_version':model['target_version'],
        'configuration':'3d_fullres', 'trainer':contract['trainer'],
        'plans_sha256':next(a['sha256'] for a in model['artifacts'] if a['path'].endswith('/plans.json')),
        'dataset_sha256':next(a['sha256'] for a in model['artifacts'] if a['path'].endswith('/dataset.json')),
        'normalization':'FROZEN_NNUNET_PLANS', 'combination_rule':'NONE_SINGLE_CHECKPOINT',
        'nnunet_version':model['package_versions']['nnunetv2'],
        'sliding_window_step':0.5, 'gaussian_blending':True,
        'test_time_augmentation_enabled':True, 'tile_step_size':0.5,
        'probability_ensemble':'NONE_SINGLE_CHECKPOINT', 'postprocessing':'NONE',
        'requested_device':device, 'network_during_inference':'EXTERNAL_CONNECTIONS_BLOCKED',
        'cpu_cuda_numerical_parity':'REQUIRES_DEVELOPMENT_SMOKE'},indent=2)+'\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
