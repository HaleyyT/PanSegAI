"""CT E1: source-aware resolution augmentation and guarded nnU-Net execution.

This standalone module is embedded in the notebook and installed as a uniquely
named nnU-Net trainer module. No historical notebook or dataset is modified.
The transform simulates acquisition degradation, NOT a geometric deformation:
the label tensor and exported image grid must remain unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_100epochs

VERSION = "ct_resolution_e1_v1"
MANIFEST_HASH = "b86118a789847d622986c580074f675e22384111041c26baabd9cf2a99cc6494"
PREPROCESS_HASH = "fb1925a99ac09530fdb5f1335728771ebd8095c2f9a8a191187fb8550424da3c"
PLAN_HASH = "5b1a87975af416905578ee8e7143c818d7c5da6458c8254f24955308b99cd533"
CASE_CONTEXT = threading.local()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def project_full_runtime(epoch_seconds, timing, cases):
    """Conservative capacity estimate: pay cold validation startup only once.

    A one-case cold run includes compilation/setup and cannot be multiplied as
    if every later patient repeats those costs. Repeat the SAME held-out case
    for a warm estimate. This is capacity planning, not another accuracy trial.
    Different case lengths and hardware load remain covered only approximately.
    """
    cold, warm = float(timing["seconds"]), float(timing["warm_seconds"])
    if (cases < 1 or not all(math.isfinite(x) and x > 0
                            for x in (epoch_seconds, cold, warm))):
        raise ValueError("Missing finite positive warm timing evidence")
    startup = max(0., cold - warm)
    return 1.25 * 100 * epoch_seconds + max(3600., startup + 1.5 * cases * warm) + 1800.


def source_spacing(properties, transpose):
    """Reader-order spacing is transposed exactly as nnU-Net preprocessing did."""
    values = np.asarray(properties["spacing"], dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid original spacing; do not silently invent geometry")
    if sorted(transpose) != [0, 1, 2]:
        raise ValueError("Expected a registered three-axis permutation")
    return values[list(transpose)]


def derive_policy(spacings, target_spacing, training_ids):
    """A single predeclared policy; bounds use TRAINING acquisition metadata only.

    The 90th percentile and 1.5x cap are conservative engineering choices,
    not paper-proven optimal hyperparameters or post-hoc validation tuning.
    """
    grid = np.asarray(target_spacing, dtype=float)
    rows = np.asarray(spacings, dtype=float)
    if grid.shape != (3,) or rows.shape != (len(training_ids), 3):
        raise ValueError("Spacing matrix and training membership disagree")
    if not np.isfinite(rows).all() or (rows <= 0).any() or (grid <= 0).any():
        raise ValueError("Non-positive/non-finite physical spacing")
    axis = int(np.argmax(grid))
    if np.count_nonzero(np.isclose(grid, grid[axis])) != 1:
        raise ValueError("No unique coarse axis: this CT policy requires review")
    upper = float(min(np.quantile(rows[:, axis], .90), 1.5 * grid[axis]))
    eligible = rows[:, axis] < upper / 1.05
    if upper <= 1.05 * grid[axis] or not eligible.any():
        raise ValueError("Training spacing does not support meaningful bounded degradation")
    return {"version": VERSION, "probability": .20, "coarse_axis": axis,
            "grid_spacing_mm": grid.tolist(), "maximum_effective_spacing_mm": upper,
            "quantile": .90, "maximum_grid_factor": 1.5,
            "minimum_spacing_increase": 1.05,
            "training_case_ids": sorted(training_ids),
            "training_coarse_spacing_quantiles_mm": np.quantile(rows[:, axis], [0, .5, .9, 1]).tolist(),
            "eligible_training_cases": int(eligible.sum()),
            "blur_model": "incremental Gaussian PSF surrogate; not scanner-calibrated",
            "labels_changed": False}


def degrade_image(image, axis, grid_mm, source_mm, effective_mm):
    """CPU patch: anti-alias, reduce coarse-axis samples, restore the same grid.

    Incremental blur respects existing source coarseness. Linear restoration
    does not recover missing information. Returned shape/dtype/device match.
    """
    if image.ndim != 4 or image.device.type != "cpu" or not image.is_floating_point():
        raise ValueError("Expected a floating CPU C×D×H×W training patch")
    if axis not in (0, 1, 2) or not all(math.isfinite(x) and x > 0 for x in (grid_mm, source_mm, effective_mm)):
        raise ValueError("Invalid degradation axis/physical scale")
    current = max(grid_mm, source_mm)
    if effective_mm <= current:
        return image
    if effective_mm > 1.5 * grid_mm + 1e-6:
        raise ValueError("Degradation exceeds the reviewed 1.5× safety cap")
    length = image.shape[axis + 1]
    small = max(2, int(round(length * grid_mm / effective_mm)))
    if small >= length:
        return image
    # Gaussian width in grid voxels; quadrature removes already-present blur.
    sigma = math.sqrt(effective_mm**2 - current**2) / (2.355 * grid_mm)
    array = gaussian_filter1d(image.detach().numpy(), sigma, axis=axis + 1, mode="nearest")
    moved = torch.from_numpy(array).movedim(axis + 1, -1).contiguous()
    shape = moved.shape
    lines = moved.reshape(-1, 1, length)
    reduced = F.interpolate(lines, size=small, mode="linear", align_corners=False)
    restored = F.interpolate(reduced, size=length, mode="linear", align_corners=False)
    result = restored.reshape(shape).movedim(-1, axis + 1).contiguous().to(image.dtype)
    if result.shape != image.shape or not torch.isfinite(result).all():
        raise ValueError("Resolution transform broke shape/finite-value invariants")
    return result


class SourceAwareResolutionTransform(ImageOnlyTransform):
    """Consume per-case spacing supplied immediately by the dataset wrapper.

    Stock nnU-Net passes image/segmentation, not properties, to transforms.
    A process/thread-local context bridges this without changing crop sampling.
    Every load overwrites context; unknown/held-out cases fail closed.
    """
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.allowed = frozenset(policy["training_case_ids"])

    def _apply_to_image(self, image, **params):
        context = getattr(CASE_CONTEXT, "value", None)
        if context is None or context[0] not in self.allowed:
            raise ValueError("Training-only source-spacing context missing or wrong case")
        case, spacing = context
        axis = self.policy["coarse_axis"]
        grid = self.policy["grid_spacing_mm"][axis]
        current = max(grid, float(spacing[axis]))
        upper = self.policy["maximum_effective_spacing_mm"]
        if current * 1.05 >= upper or torch.rand(()).item() >= self.policy["probability"]:
            return image
        effective = float(torch.empty(()).uniform_(current * 1.05, upper))
        result = degrade_image(image, axis, grid, current, effective)
        # Bounded per-worker audit: trace initial applied cases without huge logs.
        count = getattr(CASE_CONTEXT, "logged", 0)
        if count < 8:
            audit = Path(os.environ["PANSEGAI_CT_AUGMENT_AUDIT"])
            audit.mkdir(parents=True, exist_ok=True)
            with (audit / f"worker_{os.getpid()}.jsonl").open("a") as handle:
                handle.write(json.dumps({"case": case, "axis": axis, "source_mm": current,
                                        "effective_mm": effective, "shape": list(image.shape)}) + "\n")
            CASE_CONTEXT.logged = count + 1
        return result


class SpacingAwareDataset:
    """Delegate read-only dataset operations; only annotate the training sample."""
    def __init__(self, delegate, transpose):
        self.delegate = delegate
        self.transpose = transpose
        self.identifiers = delegate.identifiers

    def __getattr__(self, name):
        # Safe during multiprocessing unpickling, before delegate is populated.
        delegate = self.__dict__.get("delegate")
        if delegate is None:
            raise AttributeError(name)
        return getattr(delegate, name)

    def load_case(self, identifier):
        loaded = self.delegate.load_case(identifier)
        CASE_CONTEXT.value = (identifier, source_spacing(loaded[3], self.transpose))
        return loaded


class PanSegAICTResolution100(nnUNetTrainer_100epochs):
    """Only training acquisition augmentation differs from the 100-epoch recipe."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        # A literal signature is required by checkpoint init_args machinery.
        super().__init__(plans, configuration, fold, dataset_json, device)
        if os.environ["PANSEGAI_CT_MODE"] == "SMOKE":
            self.num_epochs = 2
        seed = int(os.environ["PANSEGAI_CT_SEED"])
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        self.print_to_log_file("E1 seed:", seed, "worker nondeterminism remains; repeat seeds for strong claims")

    def get_training_transforms(self, *args, **kwargs):
        transforms = super().get_training_transforms(*args, **kwargs)
        if os.environ["PANSEGAI_CT_ARM"] == "RESOLUTION":
            policy = json.loads(Path(os.environ["PANSEGAI_CT_POLICY"]).read_text())
            # Insert after spatial augmentation and 2D→3D restoration, BEFORE
            # intensity transforms. Do not touch existing low-resolution policy.
            indices = [i for i, t in enumerate(transforms.transforms)
                       if type(t).__name__ == "Convert2DTo3DTransform"]
            index = indices[0] + 1 if indices else 1
            transforms.transforms.insert(index, SourceAwareResolutionTransform(policy))
        return transforms

    def get_tr_and_val_datasets(self):
        train, val = super().get_tr_and_val_datasets()
        return SpacingAwareDataset(train, self.plans_manager.transpose_forward), val

    def do_split(self):
        train, val = super().do_split()
        if os.environ["PANSEGAI_CT_MODE"] == "SMOKE":
            case = os.environ["PANSEGAI_CT_SMOKE_CASE"]
            if case not in val or case in train:
                raise ValueError("Smoke prediction must be held out")
            return train, [case]
        return train, val

    def perform_actual_validation(self, save_probabilities=False):
        start = time.monotonic()
        result = super().perform_actual_validation(save_probabilities)
        timing = {"seconds": time.monotonic() - start}
        if os.environ["PANSEGAI_CT_MODE"] == "SMOKE":
            summary_path = Path(self.output_folder) / "validation/summary.json"
            first = json.loads(summary_path.read_text())["metric_per_case"]
            if len(first) != 1:
                raise ValueError("Warm benchmark must reuse the single smoke patient")
            self.print_to_log_file("Warm runtime benchmark: same checkpoint and SAME held-out case, no training")
            start = time.monotonic()
            super().perform_actual_validation(save_probabilities)
            timing["warm_seconds"] = time.monotonic() - start
            second = json.loads(summary_path.read_text())["metric_per_case"]
            keys = ("TP", "FP", "FN", "Dice")
            if (len(second) != 1 or first[0]["prediction_file"] != second[0]["prediction_file"]
                    or any(first[0]["metrics"]["1"][k] != second[0]["metrics"]["1"][k] for k in keys)):
                raise ValueError("Warm repeat changed the smoke patient's metrics")
            timing["warm_same_patient_metrics_unchanged"] = True
            timing["unique_held_out_cases"] = 1
        write_json(os.environ["PANSEGAI_CT_VALIDATION_TIMING"], timing)
        return result


def read_rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def inspect_inputs(input_root):
    """Fail closed on the exact previously audited merged CT preprocessing."""
    protocols = [p for p in input_root.rglob("manifest.csv") if file_hash(p) == MANIFEST_HASH]
    contracts = [p for p in input_root.rglob("run_contract.json") if file_hash(p) == PREPROCESS_HASH]
    if len(protocols) != 1 or len(contracts) != 1:
        raise ValueError("Attach exactly one audited merged protocol and full CT preprocessing artifact")
    manifest, contract_path = protocols[0], contracts[0]
    protocol = json.loads((manifest.parent / "provenance.json").read_text())
    contract = json.loads(contract_path.read_text())
    if protocol.get("freeze_status") != "FROZEN" or protocol.get("target_mapping") != {"0": 0, "1": 1, "2": 1}:
        raise ValueError("Wrong target: this experiment measures pancreas–tumour union")
    if contract.get("status") != "PASS" or contract.get("run_scope") != "FROZEN_DEVELOPMENT_ONLY":
        raise ValueError("Preprocessing incomplete or contains a different scope")
    rows = read_rows(manifest)
    dev = {r["case_id"] for r in rows if r["role"] == "development"}
    locked = {r["case_id"] for r in rows if r["role"] == "internal_test"}
    if len(rows) != 279 or len(dev) != 223 or len(locked) != 56 or dev & locked:
        raise ValueError("Frozen development/locked membership mismatch")
    splits = [{"train": sorted(dev - {r["case_id"] for r in rows if r["role"] == "development" and r["cv_fold"] == str(f)}),
               "val": sorted(r["case_id"] for r in rows if r["role"] == "development" and r["cv_fold"] == str(f))}
              for f in range(3)]
    if [len(s["val"]) for s in splits] != [75, 74, 74]:
        raise ValueError("Expected the unchanged three-fold development split")
    folder = contract_path.parent / "nnUNet_preprocessed" / "Dataset901_MSDTask07CT"
    if file_hash(folder / "nnUNetPlans.json") != PLAN_HASH:
        raise ValueError("Plans changed: preprocessing/context is not the matched baseline")
    plans = json.loads((folder / "nnUNetPlans.json").read_text())
    info = json.loads((folder / "dataset.json").read_text())
    config = plans["configurations"]["3d_fullres"]
    if json.loads((folder / "splits_final.json").read_text()) != splits:
        raise ValueError("Saved splits differ from the frozen protocol")
    if info["numTraining"] != 223 or set(info["labels"].values()) != {0, 1}:
        raise ValueError("Wrong dataset count or label vocabulary")
    arrays = folder / config["data_identifier"]
    data_ids = {p.name.removesuffix(".b2nd") for p in arrays.glob("*.b2nd") if not p.name.endswith("_seg.b2nd")}
    seg_ids = {p.name.removesuffix("_seg.b2nd") for p in arrays.glob("*_seg.b2nd")}
    prop_ids = {p.stem for p in arrays.glob("*.pkl")}
    if data_ids != dev or seg_ids != dev or prop_ids != dev or data_ids & locked:
        raise ValueError("Preprocessed payloads are incomplete or include locked cases")
    references = {p.name.removesuffix(".nii.gz").removesuffix(".nii") for p in (folder / "gt_segmentations").glob("*.nii*")}
    if references != dev:
        raise ValueError("Development references must be complete and locked references absent")
    return folder, plans, config, info, splits, manifest, contract_path


def load_training_metadata(folder, config, plans, train_ids):
    rows = []
    for case in train_ids:
        # These are our exact authorised nnU-Net preprocessing properties.
        # Never load arbitrary externally supplied pickle/checkpoint files.
        with (folder / config["data_identifier"] / f"{case}.pkl").open("rb") as handle:
            properties = pickle.load(handle)
        rows.append(source_spacing(properties, plans["transpose_forward"]).tolist())
    return rows


def augmentation_preview(folder, config, plans, policy, output):
    """Training-only visual/invariant pilot; not a clinical anatomy approval."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    cases = policy["training_case_ids"]
    metadata = load_training_metadata(folder, config, plans, cases)
    axis = policy["coarse_axis"]
    case = cases[int(np.argmin(np.asarray(metadata)[:, axis]))]
    data, seg, _, properties = nnUNetDatasetBlosc2(str(folder / config["data_identifier"]), [case]).load_case(case)
    # Foreground-centred crop from a training label is valid for training QA.
    locations = [v for k, v in properties["class_locations"].items() if len(v) and k != (-1, 0, 1)]
    if not locations:
        raise ValueError("Training preview case has no foreground sampling locations")
    centre = np.asarray(locations[0][len(locations[0]) // 2][1:], dtype=int)
    shape = np.asarray(data.shape[1:]); size = np.minimum(shape, config["patch_size"])
    lower = np.maximum(0, np.minimum(centre - size // 2, shape - size))
    slices = (slice(None), *(slice(int(a), int(a+b)) for a, b in zip(lower, size)))
    image = torch.tensor(np.asarray(data[slices]), dtype=torch.float32)
    label = torch.tensor(np.asarray(seg[slices]))
    old = label.clone()
    spacing = source_spacing(properties, plans["transpose_forward"])
    transformed = degrade_image(image, axis, policy["grid_spacing_mm"][axis], spacing[axis],
                                policy["maximum_effective_spacing_mm"])
    if not torch.equal(label, old) or transformed.shape != image.shape or not torch.isfinite(transformed).all():
        raise ValueError("Training preview invariants failed")
    difference = float(torch.mean(torch.abs(transformed - image)))
    if difference <= 0:
        raise ValueError("Forced training pilot did not exercise the resolution intervention")
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    # Show each array plane without claiming anatomical naming/orientation.
    for ax in range(3):
        index = min(int(centre[ax] - lower[ax]), int(size[ax]) - 1)
        original = image[0].select(ax, index).numpy()
        changed = transformed[0].select(ax, index).numpy()
        mask = label[0].select(ax, index).numpy()
        for col, values in enumerate((original, changed, np.abs(changed-original))):
            axes[ax, col].imshow(values, cmap="gray" if col < 2 else "magma")
            if col < 2 and np.any(mask == 1) and np.any(mask != 1):
                axes[ax, col].contour(mask == 1, levels=[.5], colors=["cyan"], linewidths=.6)
            axes[ax, col].set_title(f"Array plane {ax}: {['original','degraded','absolute change'][col]}")
            axes[ax, col].axis("off")
    fig.suptitle(f"TRAINING QA — {case}; same labels/grid; normalised CT, not raw HU", fontsize=13)
    fig.tight_layout(); fig.savefig(output / "training_augmentation_preview.png", dpi=150); plt.close(fig)
    result = {"status": "TRANSFORM_INVARIANTS_PASS", "training_case": case,
              "held_out_case_used": False, "source_spacing_mm": spacing.tolist(),
              "mean_absolute_change_normalised_units": difference,
              "labels_bitwise_unchanged": True, "shape_unchanged": True,
              "clinical_interpretation": "requires visual review; no clinical efficacy claim"}
    write_json(output / "augmentation_preview.json", result)
    return result


def validate_smoke(smoke, fold, arm, policy_hash, runtime_hash, split):
    expected = {"status": "SMOKE_TRAIN_AND_ONE_CASE_VALIDATION_PASS", "fold": fold,
                "arm": arm, "version": VERSION, "epochs": 2,
                "runtime_sha256": runtime_hash, "policy_sha256": policy_hash,
                "manifest_sha256": MANIFEST_HASH, "preprocessing_sha256": PREPROCESS_HASH,
                "plans_sha256": PLAN_HASH, "split": split, "locked_cases_used": 0}
    if any(smoke.get(k) != v for k, v in expected.items()):
        raise ValueError("Reviewed smoke differs from this code, policy, fold or inputs")
    ids = smoke.get("validated_cases", [])
    if len(ids) != 1 or ids[0] not in split["val"] or not smoke.get("prediction_geometry_and_metrics_verified"):
        raise ValueError("Missing verified held-out one-case smoke evaluation")
    projection = smoke.get("projected_full_seconds_conservative", math.inf)
    timing = smoke.get("validation_timing", {})
    epochs = smoke.get("epoch_seconds", [])
    if (not timing.get("warm_same_patient_metrics_unchanged")
            or timing.get("unique_held_out_cases") != 1 or len(epochs) != 2
            or not np.isclose(projection, project_full_runtime(epochs[-1], timing, len(split["val"])))):
        raise ValueError("Missing consistent warm same-patient capacity evidence")
    # Infrastructure-only budget revision after the first real smoke projected
    # 10.5 h conservatively. Keep the strict same-source gate: rerun SMOKE after
    # this revision rather than accepting evidence from a different code hash.
    # An 11 h worker cap leaves setup/reporting headroom in a 12 h notebook.
    if not math.isfinite(projection) or projection > 39600:
        raise ValueError("Smoke does not support the reviewed 11-hour full-run worker budget")


def validate_predictions(validation, folder, expected_cases, table_path=None):
    """Independently recompute binary confusion counts on exact saved references."""
    import nibabel as nib
    paths = list(validation.glob("*.nii")) + list(validation.glob("*.nii.gz"))
    case_paths = {p.name.removesuffix(".nii.gz").removesuffix(".nii"): p for p in paths}
    if set(case_paths) != set(expected_cases) or len(paths) != len(expected_cases):
        raise ValueError("Prediction membership differs from requested validation scope")
    summary = json.loads((validation / "summary.json").read_text())
    saved = {Path(r["prediction_file"]).name.removesuffix(".nii.gz").removesuffix(".nii"): r
             for r in summary["metric_per_case"]}
    if set(saved) != set(expected_cases):
        raise ValueError("Evaluator summary case membership mismatch")
    rows = []
    for case in sorted(expected_cases):
        references = [p for p in (folder / "gt_segmentations").glob(case + ".nii*")]
        if len(references) != 1:
            raise ValueError("Ambiguous reference for " + case)
        pred = nib.load(case_paths[case]); ref = nib.load(references[0])
        a = np.asanyarray(pred.dataobj); b = np.asanyarray(ref.dataobj)
        if pred.shape != ref.shape or not np.allclose(pred.affine, ref.affine, atol=1e-4, rtol=0):
            raise ValueError("Prediction/reference physical geometry mismatch: " + case)
        if not set(np.unique(a)).issubset({0, 1}) or not set(np.unique(b)).issubset({0, 1}):
            raise ValueError("Non-binary label semantics: " + case)
        tp = int(np.count_nonzero((a == 1) & (b == 1)))
        fp = int(np.count_nonzero((a == 1) & (b == 0)))
        fn = int(np.count_nonzero((a == 0) & (b == 1)))
        dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.
        old = saved[case]["metrics"]["1"]
        if any(int(old[k]) != v for k, v in (("TP", tp), ("FP", fp), ("FN", fn))):
            raise ValueError("Independent confusion counts disagree: " + case)
        if not np.isclose(old["Dice"], dice, atol=1e-8):
            raise ValueError("Independent Dice disagrees: " + case)
        ml = abs(np.linalg.det(ref.affine[:3, :3])) / 1000
        rows.append({"case_id": case, "dice": dice, "precision": tp/(tp+fp) if tp+fp else 0.,
                     "recall": tp/(tp+fn) if tp+fn else 1., "fp_ml": fp*ml, "fn_ml": fn*ml,
                     "prediction_sha256": file_hash(case_paths[case]), "reference_sha256": file_hash(references[0])})
    destination = table_path or validation.parent / "independent_case_metrics.csv"
    with Path(destination).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return rows


def write_reference_shell(source, destination, cases, ending):
    """Match evaluator filenames without modifying source voxels/geometry.

    The saved artifact can contain .nii while dataset.json requests .nii.gz.
    Compression is lossless container conversion, not another preprocessing.
    Only this run's held-out references are exposed to the evaluator shell.
    """
    import gzip
    destination.mkdir()
    for case in cases:
        matches = list(source.glob(case + ".nii*"))
        if len(matches) != 1:
            raise ValueError("Ambiguous evaluation reference " + case)
        original = matches[0]; target = destination / (case + ending)
        if original.name.endswith(ending):
            target.symlink_to(original.resolve())
        elif original.suffix == ".nii" and ending == ".nii.gz":
            with original.open("rb") as src, gzip.open(target, "wb", compresslevel=1) as dst:
                shutil.copyfileobj(src, dst)
        else:
            raise ValueError("Unsupported lossless reference container conversion")


def paired_analysis(input_root, folder, plans, config, split, fold, validation, new_rows, output):
    """Historical same-case comparison, explicitly not a seed-matched trial."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    candidates = []
    for path in input_root.rglob(f"fold_{fold}_run_contract.json"):
        contract = json.loads(path.read_text())
        if (contract.get("trainer") == "nnUNetTrainer_100epochs"
                and contract.get("frozen_manifest_sha256") == MANIFEST_HASH
                and contract.get("preprocessing_contract_sha256") == PREPROCESS_HASH):
            candidates.append((path, contract))
    if len(candidates) != 1:
        raise ValueError("Attach exactly the existing same-fold merged baseline output")
    path, baseline = candidates[0]
    original_validation = path.parent / baseline["validation_relative_path"]
    if file_hash(original_validation / "summary.json") != baseline["validation_summary_sha256"]:
        raise ValueError("Baseline summary no longer matches its saved run contract")
    old_rows = validate_predictions(original_validation, folder, split["val"], output / "baseline_independent_case_metrics.csv")
    old_by_id = {r["case_id"]: r for r in old_rows}
    rows = []
    for new in new_rows:
        case = new["case_id"]; old = old_by_id[case]
        with (folder / config["data_identifier"] / f"{case}.pkl").open("rb") as handle:
            spacing = source_spacing(pickle.load(handle), plans["transpose_forward"])
        record = {"case_id": case, "original_anisotropy": float(max(spacing)/min(spacing)),
                  "original_coarse_spacing_mm": float(max(spacing))}
        for metric in ("dice", "precision", "recall", "fp_ml", "fn_ml"):
            record.update({f"baseline_{metric}": old[metric], f"candidate_{metric}": new[metric],
                           f"delta_{metric}": new[metric]-old[metric]})
        rows.append(record)
    with (output / "paired_case_changes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    delta = np.array([r["delta_dice"] for r in rows]); rng = np.random.default_rng(20261007)
    draws = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1)
    # Fixed threshold from the earlier 223-case development analysis. This is
    # exploratory hypothesis evaluation, not a novel independent discovery.
    high = np.array([r["original_anisotropy"] >= 3.710145615795129 for r in rows])
    summary = {"cases": len(rows), "mean_paired_dice_change": float(delta.mean()),
               "conditional_case_bootstrap_interval": np.quantile(draws, [.025,.975]).tolist(),
               "improved": int((delta>0).sum()), "regressed": int((delta<0).sum()),
               "baseline_mean_dice": float(np.mean([r["baseline_dice"] for r in rows])),
               "candidate_mean_dice": float(np.mean([r["candidate_dice"] for r in rows])),
               "baseline_dice_below_07": sum(r["baseline_dice"] < .7 for r in rows),
               "candidate_dice_below_07": sum(r["candidate_dice"] < .7 for r in rows),
               "high_anisotropy_cases": int(high.sum()),
               "high_anisotropy_mean_dice_change": float(delta[high].mean()) if high.any() else None,
               "other_cases_mean_dice_change": float(delta[~high].mean()) if (~high).any() else None,
               "mean_recall_change": float(np.mean([r["delta_recall"] for r in rows])),
               "mean_fp_ml_change": float(np.mean([r["delta_fp_ml"] for r in rows])),
               "mean_fn_ml_change": float(np.mean([r["delta_fn_ml"] for r in rows])),
               "historical_baseline_summary_sha256": baseline["validation_summary_sha256"],
               "limits": ["Historical seed unknown; package/worker differences and training variance can confound attribution",
                          "One fold, not complete 223-case OOF", "Conditional case bootstrap does not measure retraining variability",
                          "Development analysis is not unseen-centre validation"],
               "improvement_accepted": False}
    write_json(output / "paired_comparison_summary.json", summary)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0,0].scatter([r["baseline_dice"] for r in rows], [r["candidate_dice"] for r in rows], c=high, cmap="coolwarm")
    axes[0,0].plot([0,1],[0,1], "k--"); axes[0,0].set(xlabel="Baseline Dice", ylabel="Candidate Dice", title="Each held-out case; red = high anisotropy")
    ordered = sorted(rows, key=lambda r:r["delta_dice"])
    axes[0,1].bar(range(len(rows)), [r["delta_dice"] for r in ordered], color=["#b64747" if r["delta_dice"]<0 else "#168578" for r in ordered])
    axes[0,1].axhline(0,color="black",lw=.7); axes[0,1].set(xlabel="All cases ordered by change",ylabel="Candidate − baseline Dice",title="Regressions are not hidden")
    axes[1,0].scatter([r["delta_fp_ml"] for r in rows],[r["delta_fn_ml"] for r in rows])
    axes[1,0].axhline(0,color="black",lw=.7); axes[1,0].axvline(0,color="black",lw=.7)
    axes[1,0].set(xlabel="Change in false-positive volume (mL)",ylabel="Change in missed volume (mL)",title="Lower left improves both volume errors")
    axes[1,1].scatter([r["original_coarse_spacing_mm"] for r in rows],delta)
    axes[1,1].axhline(0,color="black",lw=.7); axes[1,1].set(xlabel="Original coarse spacing (mm)",ylabel="Dice change",title="Physical spacing, not anisotropy ratio alone")
    fig.suptitle("Development paired comparison — no multi-centre efficacy claim")
    fig.tight_layout(); fig.savefig(output / "paired_performance_and_tradeoffs.png",dpi=160); plt.close(fig)
    overlay_ids = list(dict.fromkeys([r["case_id"] for r in sorted(rows,key=lambda r:r["baseline_dice"])[:2]] +
                                     [ordered[0]["case_id"],ordered[-1]["case_id"]]))
    make_error_overlays(folder, plans, config, validation, original_validation, overlay_ids, output)
    lines = ["# E1: interpretation of this fold", "", "## Summary", "",
             f"Paired mean Dice change: {summary['mean_paired_dice_change']:+.4f}; "
             f"baseline {summary['baseline_mean_dice']:.4f}, candidate {summary['candidate_mean_dice']:.4f}.",
             "Do not accept on mean Dice alone: inspect all-case regressions, recall and FP/FN trade-offs.", "",
             "## What to inspect", "", "- paired_case_changes.csv: every held-out case, including worsened cases.",
             "- paired_performance_and_tradeoffs.png: mean improvement versus reliability trade-offs.",
             "- error_overlays/: automatically chosen baseline tail, largest regression and largest gain.",
             "- Overlay CT is normalised/resampled preprocessing output, NOT original HU or clinical-resolution evidence.", "",
             "## Acceptance is deliberately not automatic", "",
             "Complete all three held-out folds, assess matched CONTROL seeds, preserve typical-case precision, and review substantial regressions.",
             "Use a compatible untouched external centre only after freezing the candidate.",
             "These development results do not establish multi-centre generalisation.", "",
             "## Uncertainty", "", *summary["limits"]]
    (output / "Result_Interpretation.md").write_text("\n".join(lines)+"\n")
    return summary


def make_error_overlays(folder, plans, config, candidate, baseline, cases, output):
    """Map exported masks back to the registered preprocessed CT grid for QA.

    Numerical metrics above remain on the original reference grid. These
    categorical resampled overlays are qualitative only, not new GT evidence.
    """
    import matplotlib.pyplot as plt
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    manager = PlansManager(plans); configuration = manager.get_configuration("3d_fullres")
    reader = manager.image_reader_writer_class()
    destination = output / "error_overlays"; destination.mkdir()
    for case in cases:
        data, seg, _, props = nnUNetDatasetBlosc2(str(folder/config["data_identifier"]),[case]).load_case(case)
        image = np.asarray(data[:])[0]; truth = np.asarray(seg[:])[0] == 1
        masks = []
        for root in (baseline,candidate):
            files = list(root.glob(case+".nii*"))
            if len(files)!=1: raise ValueError("Ambiguous overlay prediction")
            raw, _ = reader.read_seg(str(files[0]))
            transposed = raw.transpose([0]+[i+1 for i in plans["transpose_forward"]])
            bbox = props["bbox_used_for_cropping"]
            cropped = transposed[(slice(None),*(slice(a,b) for a,b in bbox))]
            restored = configuration.resampling_fn_seg(cropped, image.shape,
                        source_spacing(props,plans["transpose_forward"]),configuration.spacing)
            masks.append(np.asarray(restored)[0] == 1)
        points = np.argwhere(truth)
        if not len(points): raise ValueError("Empty overlay reference")
        centre = np.median(points,axis=0).astype(int)
        fig, axes = plt.subplots(3,2,figsize=(9,11))
        for axis in range(3):
            ct = np.take(image,centre[axis],axis=axis); gt = np.take(truth,centre[axis],axis=axis)
            for col, mask in enumerate(masks):
                prediction = np.take(mask,centre[axis],axis=axis)
                rgba = np.zeros((*gt.shape,4))
                rgba[gt & prediction] = [0,.8,.5,.35]
                rgba[gt & ~prediction] = [1,.2,.2,.65]
                rgba[~gt & prediction] = [1,.8,0,.65]
                axes[axis,col].imshow(ct,cmap="gray"); axes[axis,col].imshow(rgba)
                axes[axis,col].set_title(f"Array plane {axis} — {['baseline','candidate'][col]}")
                axes[axis,col].axis("off")
        fig.suptitle(f"{case}: green TP; red missed GT; yellow extra prediction\nNormalised/resampled CT; qualitative grid, not clinical HU", fontsize=12)
        fig.tight_layout(); fig.savefig(destination/f"{case}.png",dpi=150); plt.close(fig)


def run(args):
    from importlib.metadata import version
    if version("nnunetv2") != "2.8.1" or version("batchgeneratorsv2") != "0.3.5":
        raise ValueError("Pinned nnU-Net/transform versions are required")
    if not torch.cuda.is_available():
        raise ValueError("Enable CUDA GPU: CPU tests are not a Kaggle training smoke")
    if args.output_root.exists():
        raise ValueError("Use a fresh output directory; never silently reuse previous checkpoints")
    args.output_root.mkdir(parents=True)
    output = args.output_root
    folder, plans, config, info, splits, manifest, contract_path = inspect_inputs(args.input_root)
    split = splits[args.fold]
    policy = derive_policy(load_training_metadata(folder, config, plans, split["train"]),
                           config["spacing"], split["train"])
    policy_path = output / "resolution_policy.json"; write_json(policy_path, policy)
    runtime_hash = file_hash(__file__); policy_hash = file_hash(policy_path)
    if args.mode == "FULL":
        if args.smoke_approval is None:
            raise ValueError("FULL requires downloaded and reviewed passing smoke evidence")
        validate_smoke(json.loads(args.smoke_approval.read_text()), args.fold, args.arm,
                       policy_hash, runtime_hash, split)
    augmentation_preview(folder, config, plans, policy, output)
    local = output / "nnUNet_preprocessed" / folder.name; local.mkdir(parents=True)
    for path in folder.iterdir():
        if path.name == "gt_segmentations":
            cases = split["val"][:1] if args.mode == "SMOKE" else split["val"]
            write_reference_shell(path, local / path.name, cases, info["file_ending"])
        elif path.is_dir():
            (local / path.name).symlink_to(path.resolve(), target_is_directory=True)
        elif path.is_file():
            shutil.copy2(path, local / path.name)
    import nnunetv2
    # Register a unique module only in this disposable Kaggle environment.
    module = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/PanSegAICTResolutionE1.py"
    if module.exists() and file_hash(module) != runtime_hash:
        raise ValueError("Existing custom trainer differs; use a clean notebook session")
    shutil.copy2(__file__, module)
    results = output / "nnUNet_results"
    env = dict(os.environ, nnUNet_raw=str(output / "unused_raw"), nnUNet_preprocessed=str(local.parent),
               nnUNet_results=str(results), nnUNet_compile="true", OMP_NUM_THREADS="2",
               nnUNet_n_proc_DA="2", nnUNet_n_proc_export="2", MPLBACKEND="Agg",
               PANSEGAI_CT_MODE=args.mode, PANSEGAI_CT_ARM=args.arm,
               PANSEGAI_CT_POLICY=str(policy_path), PANSEGAI_CT_SEED=str(args.seed),
               PANSEGAI_CT_AUGMENT_AUDIT=str(output / "augmentation_audit"),
               PANSEGAI_CT_SMOKE_CASE=split["val"][0],
               PANSEGAI_CT_VALIDATION_TIMING=str(output / "validation_timing.json"),
               PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0")
    command = ["nnUNetv2_train", "901", "3d_fullres", str(args.fold),
               "-tr", "PanSegAICTResolution100", "-p", "nnUNetPlans", "-device", "cuda"]
    write_json(output / "run_intent.json", {"version": VERSION, "mode": args.mode, "arm": args.arm,
               "fold": args.fold, "split": split, "epochs": 2 if args.mode == "SMOKE" else 100,
               "seed": args.seed, "runtime_sha256": runtime_hash, "policy_sha256": policy_hash,
               "manifest_sha256": file_hash(manifest), "preprocessing_sha256": file_hash(contract_path),
               "command": command, "gpu": torch.cuda.get_device_name(0),
               "versions": {p: version(p) for p in ["torch", "nnunetv2", "batchgeneratorsv2", "numpy", "scipy", "blosc2"]},
               "training_reproducibility_limit": "multiprocess nondeterminism; historical training seed unknown",
               "clinical_or_multicentre_success_claim": False})
    started = time.monotonic()
    log_path = output / "training.log"
    timeout = 3600 if args.mode == "SMOKE" else 39600
    with log_path.open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
            raise RuntimeError("Predeclared runtime budget exceeded; outputs preserved")
    if code:
        print(log_path.read_text()[-12000:])
        raise RuntimeError("Training failed; do not promote to FULL")
    checkpoint = results / folder.name / "PanSegAICTResolution100__nnUNetPlans__3d_fullres" / f"fold_{args.fold}" / "checkpoint_final.pth"
    # Only load the checkpoint just generated by our own subprocess.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    epochs = 2 if args.mode == "SMOKE" else 100
    if saved["current_epoch"] != epochs or saved["trainer_name"] != "PanSegAICTResolution100":
        raise ValueError("Final checkpoint trainer/epoch mismatch")
    del saved
    cases = split["val"][:1] if args.mode == "SMOKE" else split["val"]
    metrics = validate_predictions(checkpoint.parent / "validation", folder, cases)
    if args.arm == "RESOLUTION":
        audits = list((output / "augmentation_audit").glob("*.jsonl"))
        if not audits or not any(p.stat().st_size for p in audits):
            raise ValueError("No evidence that the new transform actually ran")
    timings = [float(v) for v in re.findall(r"Epoch time:\s*([0-9.]+)", log_path.read_text())]
    if len(timings) != epochs:
        raise ValueError("Training epoch timing/count evidence missing")
    validation_timing = json.loads((output / "validation_timing.json").read_text())
    validation_seconds = validation_timing["seconds"]
    projection = project_full_runtime(timings[-1], validation_timing, len(split["val"])) if args.mode == "SMOKE" else None
    evidence = {"status": "SMOKE_TRAIN_AND_ONE_CASE_VALIDATION_PASS" if args.mode == "SMOKE" else "FULL_FOLD_TRAIN_AND_VALIDATION_PASS",
                "version": VERSION, "mode": args.mode, "arm": args.arm, "fold": args.fold,
                "epochs": epochs, "split": split, "validated_cases": cases, "seed": args.seed,
                "runtime_sha256": runtime_hash, "policy_sha256": policy_hash,
                "manifest_sha256": MANIFEST_HASH, "preprocessing_sha256": PREPROCESS_HASH,
                "plans_sha256": PLAN_HASH, "locked_cases_used": 0,
                "prediction_geometry_and_metrics_verified": True,
                "checkpoint_sha256": file_hash(checkpoint), "checkpoint_relative_path": str(checkpoint.relative_to(output)),
                "validation_summary_sha256": file_hash(checkpoint.parent / "validation/summary.json"),
                "elapsed_seconds": time.monotonic() - started, "epoch_seconds": timings,
                "validation_seconds": validation_seconds, "validation_timing": validation_timing,
                "projected_full_seconds_conservative": projection,
                "mean_dice": float(np.mean([r["dice"] for r in metrics])),
                "quality_improvement_proven": False}
    if args.mode == "FULL":
        evidence["paired_comparison"] = paired_analysis(args.input_root,folder,plans,config,split,args.fold,
                                      checkpoint.parent/"validation",metrics,output)
    write_json(output / "experiment_contract.json", evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2], default=2)
    parser.add_argument("--mode", choices=["SMOKE", "FULL"], default="SMOKE")
    parser.add_argument("--arm", choices=["RESOLUTION", "CONTROL"], default="RESOLUTION")
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--smoke-approval", type=Path)
    arguments = parser.parse_args()
    try:
        run(arguments)
    except Exception as error:
        if arguments.output_root.exists():
            write_json(arguments.output_root / "failure.json", {"status": "FAILED_NOT_ACCEPTED", "error": str(error)})
        raise
