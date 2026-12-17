"""Isolated, cancellable TotalSegmentator web worker."""
import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
import nibabel as nib
from pansegai.inference.backends import TotalSegmentatorBackend, _sha256_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("--fast", action="store_true")
    parser.add_argument('--task', choices=['total', 'total_mr'], default='total')
    args = parser.parse_args()
    if args.task == 'total_mr' and args.fast:
        raise ValueError('MRI development review requires standard-resolution full-scan inference.')
    if version("TotalSegmentator") != "2.18.0":
        raise RuntimeError("Web adapter requires TotalSegmentator 2.18.0.")
    from totalsegmentator.config import get_weights_dir
    from totalsegmentator.python_api import get_task_config
    weights = get_weights_dir().resolve()
    config_home = args.directory / "config"
    config_home.mkdir()
    (config_home / "config.json").write_text(json.dumps({"totalseg_id":"pansegai_local", "send_usage_stats":False,"prediction_counter":0}))
    os.environ["TOTALSEG_HOME_DIR"] = str(config_home)
    os.environ["TOTALSEG_WEIGHTS_PATH"] = str(weights)
    task = get_task_config(args.task, fast=args.fast, robust_crop=False, quiet=True)
    task_ids = task["task_id"] if isinstance(task["task_id"], list) else [task["task_id"]]
    # Pinned 2.18.0 CT ROI path uses the 6 mm coarse model when robust_crop=False.
    task_ids = sorted(set(task_ids + ([298] if args.task == 'total' else [])))
    result = TotalSegmentatorBackend(fast=args.fast, task=args.task).predict(nib.load(args.directory / "image.nii.gz"), device=args.device)
    result.provenance.update({"training_exposure": "UNKNOWN_PRETRAINING_EXPOSURE", "coarse_roi_crop": args.task == 'total', "inference_extent": 'full scan' if args.task == 'total_mr' else 'upstream coarse ROI crop'})
    inventory = []
    for task_id in task_ids:
        for folder in sorted(weights.glob(f"Dataset{task_id:03d}_*")):
            for asset in sorted(folder.rglob("*")):
                if asset.is_file() and asset.suffix in {".pth", ".json"}:
                    inventory.append({"path": str(asset.relative_to(weights)), "sha256": _sha256_file(asset)})
    result.provenance.update({"task_configuration": task, "weight_asset_inventory": inventory,
                             "weight_hash_verification": "LOCAL_ASSET_INVENTORY; not a frozen external-evaluation binding", "usage_telemetry": False})
    nib.save(result.mask, args.directory / "mask.nii.gz")
    (args.directory / "backend.json").write_text(json.dumps(result.provenance, indent=2))


if __name__ == "__main__":
    main()
