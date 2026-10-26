"""Single-case CPU inference through nnU-Net's official sequential API."""

from __future__ import annotations

import argparse
from importlib.metadata import version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', required=True)
    parser.add_argument('-o', required=True)
    parser.add_argument('--model-folder', required=True)
    parser.add_argument('-f', type=int, required=True)
    parser.add_argument('-chk', required=True)
    parser.add_argument('-device', choices=['cpu'], required=True)
    parser.add_argument('-npp', type=int, choices=[1], required=True)
    parser.add_argument('-nps', type=int, choices=[1], required=True)
    # Retain the backend command's contract identifiers in process logs.
    parser.add_argument('-d', required=True)
    parser.add_argument('-c', required=True)
    parser.add_argument('-tr', required=True)
    parser.add_argument('-p', required=True)
    parser.add_argument('--disable_tta', action='store_true')
    args = parser.parse_args(argv)
    if version('nnunetv2') != '2.8.1':
        raise RuntimeError('Sequential inference requires nnunetv2==2.8.1.')

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=not args.disable_tta,
        perform_everything_on_device=False,
        device=torch.device('cpu'),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        args.model_folder, use_folds=(args.f,), checkpoint_name=args.chk,
    )
    print(f'CPU sequential inference; torch threads={torch.get_num_threads()}', flush=True)
    predictor.predict_from_files_sequential(
        args.i, args.o, save_probabilities=False, overwrite=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
