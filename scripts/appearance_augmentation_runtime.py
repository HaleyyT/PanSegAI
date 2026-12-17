"""Fresh, guarded CT/MRI appearance ablation. No network submission API.

Original input verification helpers are reused, never their intervention or
trainers. Full inference uses every frozen fold-2 held-out development case.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import shutil
import signal
import time

import blosc2
import numpy as np
import torch
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_100epochs
import bounded_appearance_augmentation as appearance
import appearance_evaluation as evaluation
import ct_resolution_runtime as ct_inputs
import mri_z_runtime as mri_inputs

def stage_directory(source, destination):
    """Use a private copy only when Windows denies directory-link privileges.

    No elevation or source modification. Other IO failures remain errors.
    Large preprocessing directories can require equivalent extra disk space.
    """
    try:
        destination.symlink_to(source.resolve(), target_is_directory=True)
    except OSError as exc:
        if os.name != 'nt' or getattr(exc, 'winerror', None) != 1314:
            raise
        print(f'Windows denied directory-link privileges; copying {source} to {destination}', flush=True)
        shutil.copytree(source, destination)


def stage_references(source, destination, cases, ending):
    """Retain the frozen reference-shell conversion; copy denied Windows links.

    The historical CT runtime stays byte-identical to its approved pilot seal.
    Its fresh destination may already contain earlier successful entries.
    """
    try:
        ct_inputs.write_reference_shell(source, destination, cases, ending)
    except OSError as exc:
        if os.name != 'nt' or getattr(exc, 'winerror', None) != 1314:
            raise
        for case in cases:
            target = destination / (case + ending)
            if target.exists():
                continue
            matches = list(source.glob(case + '.nii*'))
            if len(matches) != 1:
                raise ValueError('Ambiguous evaluation reference ' + case)
            original = matches[0]
            if original.name.endswith(ending):
                shutil.copy2(original, target)
            elif original.suffix == '.nii' and ending == '.nii.gz':
                import gzip
                with original.open('rb') as src, gzip.open(target, 'wb', compresslevel=1) as dst:
                    shutil.copyfileobj(src, dst)
            else:
                raise ValueError('Unsupported lossless reference container conversion')


VERSION = "ct_mri_bounded_appearance_v1"
TRAINER = "PanSegAIBoundedAppearance100"
BUDGET = 36000
SEED = 20261008
MRI_INVENTORY = "7584881f8d2550cfd993b8bc53461e8e82f3aa14c53874c1b890363882db9b80"
write_json, sha = mri_inputs.write_json, evaluation.sha


def execution_scope(mode, selected, split):
    """One-case technical check is NEVER a five-epoch capacity approval."""
    if mode not in ("ONE_CASE", "SMOKE", "FULL"):
        raise ValueError("Unknown execution mode")
    return dict(epochs={"ONE_CASE": 1, "SMOKE": 5, "FULL": 100}[mode],
                cases=selected[:1] if mode == "ONE_CASE" else selected if mode == "SMOKE" else split["val"],
                status={"ONE_CASE": "APPEARANCE_ONE_CASE_EXECUTION_PASS", "SMOKE": "APPEARANCE_SMOKE_EXECUTION_PASS",
                        "FULL": "APPEARANCE_FULL_EXECUTION_PASS"}[mode])


def install_transform(transform, settings, arm, audit_root):
    names = [type(t).__name__ for t in transform.transforms]
    # Exact reviewed nnU-Net 2.8.1 chain; fail if a future library rearranges it.
    if names.count("SpatialTransform") != 1 or names.count("RemoveLabelTransform") != 1:
        raise ValueError("Unexpected stock training-transform chain")
    last_geometry = names.index("Convert2DTo3DTransform") if "Convert2DTo3DTransform" in names else names.index("SpatialTransform")
    operator = appearance.BoundedAppearanceTransform(settings, arm, SEED, audit_root)
    transform.transforms.insert(last_geometry + 1, operator)
    return transform


def validate_approval(evidence, review, binding, split, selected, workloads, modality, arm, quota, now=None):
    """Recompute evidence, never trust a manually edited capacity boolean."""
    expected = dict(status="APPEARANCE_SMOKE_EXECUTION_PASS", version=VERSION, mode="SMOKE",
                    modality=modality, arm=arm, fold=2, seed=SEED, epochs=5,
                    binding=binding, split=split, validated_cases=selected, workloads=workloads,
                    locked_cases_used=0, native_exports_verified=True, finite_training_verified=True,
                    augmentation_audit_verified=True)
    if any(evidence.get(k) != v for k, v in expected.items()):
        raise ValueError("Require exact same-arm appearance smoke; old E1/E2/Z evidence is invalid")
    capacity = mri_inputs.project_capacity(evidence["epoch_seconds"], evidence["validation_timing"],
                                          workloads, selected, evidence["capacity"]["setup_seconds"])
    if capacity != evidence["capacity"] or not capacity["full_runtime_gate_pass"]:
        raise ValueError("New augmentation fails the conservative 10-hour gate")
    canonical = hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (review.get("status") != "BOUNDED_APPEARANCE_SMOKE_REVIEW_PASS"
            or review.get("canonical_contract_sha256") != canonical
            or review.get("qc_index_sha256") != evidence.get("qc_index_sha256")
            or any(review.get(k) is not True for k in ("visual_qc_accepted", "exports_independently_verified", "duplicate_check_completed"))
            or not review.get("reviewer") or not review.get("reviewed_at_utc")):
        raise ValueError("Require a separate named review of this exact smoke, exports and training QC")
    now = now or datetime.now(timezone.utc)
    try:
        checked = datetime.fromisoformat(quota["checked_at_utc"].replace("Z", "+00:00"))
        age = (now - checked).total_seconds()
        remaining, reserved = quota["remaining_gpu_hours"], quota["reserved_active_gpu_hours"]
        required = 2 * capacity["projected_total_seconds"] / 3600 + 2
        valid = (quota["source"] == "official_kaggle_quota" and quota["account"]
                 and 0 <= age <= 21600 and all(math.isfinite(v) and v >= 0 for v in (remaining, reserved))
                 and remaining - reserved >= required)
    except (KeyError, ValueError, TypeError):
        valid = False
    if not valid:
        raise ValueError("Require a fresh official quota snapshot for the executing account, including active reservations")
    return capacity


class PanSegAIBoundedAppearance100(nnUNetTrainer_100epochs):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = execution_scope(os.environ["PANSEGAI_AP_MODE"], [], {"val": []})["epochs"]
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        self._final_case = None

    def initialize(self):
        super().initialize()
        net = getattr(self.network, "_orig_mod", self.network)
        digest = hashlib.sha256()
        for name, tensor in sorted(net.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
        write_json(Path(self.output_folder) / "initialisation.json", dict(seed=SEED,
                   initial_state_sha256=digest.hexdigest(), deterministic_training_guaranteed=False))

    def do_split(self):
        train, val = super().do_split()
        expected = json.loads(Path(os.environ["PANSEGAI_AP_SPLIT"]).read_text())
        if sorted(train) != sorted(expected["train"]) or sorted(val) != sorted(expected["val"]):
            raise ValueError("Trainer split differs from frozen development fold")
        if self._final_case is not None:
            if self._final_case not in val or self._final_case in train:
                raise ValueError("Smoke inference must be held out")
            return train, [self._final_case]
        return train, val

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch = self.configuration_manager.patch_size
        rotation, dummy, initial, mirrors = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        if self.is_cascaded or self.label_manager.has_regions or self.label_manager.ignore_label is not None:
            raise ValueError("Only the reviewed single-channel binary, noncascade plan is supported")
        scales = self._get_deep_supervision_scales()
        common = dict(is_cascaded=False, foreground_labels=self.label_manager.foreground_labels,
                      regions=None, ignore_label=None)
        transform = self.get_training_transforms(patch, rotation, scales, mirrors, dummy,
                        use_mask_for_norm=self.configuration_manager.use_mask_for_norm, **common)
        transform = install_transform(transform, appearance.policy(os.environ["PANSEGAI_AP_MODALITY"]),
                                      os.environ["PANSEGAI_AP_ARM"], os.environ["PANSEGAI_AP_AUDIT"])
        validation_transform = self.get_validation_transforms(scales, **common)
        tr, val = self.get_tr_and_val_datasets()
        expected = json.loads(Path(os.environ["PANSEGAI_AP_SPLIT"]).read_text())
        if set(tr.identifiers) != set(expected["train"]) or set(val.identifiers) != set(expected["val"]):
            raise ValueError("Dataloader membership differs from frozen fold")
        write_json(Path(self.output_folder) / "dataloader_scope.json", dict(training_cases=sorted(tr.identifiers),
                   validation_cases=sorted(val.identifiers), training_transform=[type(t).__name__ for t in transform.transforms],
                   validation_transform=[type(t).__name__ for t in validation_transform.transforms],
                   oversample_foreground_percent=self.oversample_foreground_percent,
                   probabilistic_oversampling=self.probabilistic_oversampling,
                   audit_limitation="Patch audits prove hook invariants, not per-case/epoch exposure counts"))
        kwargs = dict(oversample_foreground_percent=self.oversample_foreground_percent,
                      probabilistic_oversampling=self.probabilistic_oversampling)
        # Same stock loader and crop selection in BOTH arms; no dataset wrapper.
        dl_tr = nnUNetDataLoader(tr, self.batch_size, initial, patch, self.label_manager, transforms=transform, **kwargs)
        dl_val = nnUNetDataLoader(val, self.batch_size, patch, patch, self.label_manager, transforms=validation_transform, **kwargs)
        train_gen = NonDetMultiThreadedAugmenter(dl_tr, None, num_processes=2, num_cached=6,
                     seeds=[SEED + 1001, SEED + 1002], pin_memory=self.device.type == "cuda", wait_time=.002)
        val_gen = NonDetMultiThreadedAugmenter(dl_val, None, num_processes=1, num_cached=3,
                     seeds=[SEED + 2001], pin_memory=self.device.type == "cuda", wait_time=.002)
        next(train_gen)
        next(val_gen)
        return train_gen, val_gen

    def perform_actual_validation(self, save_probabilities=True):
        if os.environ["PANSEGAI_AP_MODE"] == "FULL":
            return super().perform_actual_validation(True)
        from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder
        selection = json.loads(Path(os.environ["PANSEGAI_AP_SELECTION"]).read_text())
        original = self.output_folder
        destination = Path(original) / "validation"
        destination.mkdir(exist_ok=False)
        records = []
        try:
            for case in selection["selected_cases"]:
                metrics, seconds = [], []
                for repeat in ("cold", "warm"):
                    self._final_case = case
                    self.output_folder = str(Path(original) / "timing_validation" / case / repeat)
                    Path(self.output_folder).mkdir(parents=True)
                    started = time.monotonic()
                    super().perform_actual_validation(True)
                    seconds.append(time.monotonic() - started)
                    source = Path(self.output_folder) / "validation"
                    rows = json.loads((source / "summary.json").read_text())["metric_per_case"]
                    if len(rows) != 1:
                        raise ValueError("Unexpected smoke inference scope")
                    metrics.append({k: rows[0]["metrics"]["1"][k] for k in ("TP", "FP", "FN", "Dice")})
                if metrics[0] != metrics[1]:
                    raise ValueError("Repeated inference changed confusion counts")
                for ending in (self.dataset_json["file_ending"], ".npz", ".pkl"):
                    shutil.copy2(source / (case + ending), destination / (case + ending))
                records.append(dict(case_id=case, tile_count=selection["workloads"][case],
                                    cold_seconds=seconds[0], warm_seconds=seconds[1]))
            compute_metrics_on_folder(str(Path(self.preprocessed_dataset_folder_base) / "gt_segmentations"),
                       str(destination), str(destination / "summary.json"), self.plans_manager.image_reader_writer_class(),
                       ".nii.gz", [1], ignore_label=None, num_processes=2, chill=True)
            write_json(os.environ["PANSEGAI_AP_TIMING"], dict(repeat_metrics_unchanged=True, cases=records))
        finally:
            self.output_folder, self._final_case = original, None


def training_qc(folder, config, split, settings, output):
    """Fixed first three TRAINING IDs. Forced application is illustrative only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dataset = infer_dataset_class(str(folder / config["data_identifier"]))(str(folder / config["data_identifier"]), split["train"])
    directory = output / "training_qc"
    directory.mkdir()
    records = []
    for index, case in enumerate(sorted(split["train"])[:3]):
        data, seg, _, props = dataset.load_case(case)
        locations = props["class_locations"].get(1)
        if locations is None or not len(locations):
            raise ValueError("Training foreground metadata missing")
        centre = np.asarray(locations[len(locations) // 2][1:]).astype(int)
        shape, size = np.asarray(data.shape[1:]), np.minimum(data.shape[1:], config["patch_size"])
        start = np.maximum(0, np.minimum(centre - size // 2, shape - size))
        crop = (slice(None), *(slice(int(a), int(a + n)) for a, n in zip(start, size)))
        image, label = torch.tensor(np.asarray(data[crop]), dtype=torch.float32), torch.tensor(np.asarray(seg[crop]))
        changed, audit = appearance.augment(image, label, settings, torch.Generator().manual_seed(SEED + index), force=True)
        if not audit["actually_applied"]:
            raise ValueError("Training QC did not exercise the operator")
        z = int(np.clip(centre[0] - start[0], 0, size[0] - 1))
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        low, high = np.percentile(image[0, z].numpy(), [1, 99])
        for ax, values, title in zip(axes, (image[0, z].numpy(), changed[0, z].numpy(), (changed - image)[0, z].abs().numpy()), ("Original", "Bounded appearance", "Absolute difference")):
            ax.imshow(values, cmap="gray" if title != "Absolute difference" else "magma",
                      **({"vmin": low, "vmax": high} if title != "Absolute difference" else {}))
            if title != "Absolute difference" and (label[0, z] == 1).any() and (label[0, z] == 0).any():
                ax.contour(label[0, z].numpy() == 1, levels=[.5], colors=["cyan"], linewidths=.5)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"TRAINING ONLY: {case}; forced example; normalised units, not HU")
        fig.tight_layout()
        path = directory / f"{case}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        records.append(dict(case_id=case, panel_sha256=sha(path), forced_example=True, **audit))
    write_json(directory / "index.json", dict(training_only=True, cases=records, visual_review_required=True))
    return sha(directory / "index.json")


def inspect_data(root, modality):
    if modality == "CT":
        folder, plans, config, dataset, splits, manifest, contract = ct_inputs.inspect_inputs(root)
        expected = (149, 74)
        hashes = dict(manifest=sha(manifest), preprocessing_contract=sha(contract), plan=sha(folder / "nnUNetPlans.json"))
        # Original CT helper validates membership/config. Also bind actual bytes
        # now, and require identical inventory at FULL, not just file names.
        inventory = {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
        hashes["payload_inventory"] = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
        source = {c: "MSD_CT" for c in splits[2]["val"]}  # No centre labels invented.
    else:
        _, _, folder, plans, config, dataset, splits, manifest_rows = mri_inputs.inspect_inputs(root)
        index = folder.parent.parent / "artifact_integrity.json"
        if sha(index) != MRI_INVENTORY:
            raise ValueError("MRI authority changed: do not substitute later preprocessing")
        hashes = dict(manifest=mri_inputs.MANIFEST_HASH, preprocessing_contract=mri_inputs.PREPROCESS_HASH,
                      plan=mri_inputs.PLAN_HASH, payload_inventory=sha(index))
        code_markers = list(root.rglob("mri_workflow_code.json"))
        if len(code_markers) != 1:
            raise ValueError("Ambiguous MRI workflow code package")
        hashes["workflow_code_inventory"] = sha(code_markers[0].parent / "integrity.json")
        expected = (200, 100)
        tr_groups = {manifest_rows[c]["dependency_group_id"] for c in splits[2]["train"]}
        if tr_groups & {manifest_rows[c]["dependency_group_id"] for c in splits[2]["val"]}:
            raise ValueError("Dependency group leakage")
        source = {c: c.split("_")[0] for c in splits[2]["val"]}
    split = splits[2]
    if (len(split["train"]), len(split["val"])) != expected or set(split["train"]) & set(split["val"]):
        raise ValueError("Frozen split mismatch")
    if (plans["transpose_forward"] != [0, 1, 2] or plans["image_reader_writer"] != "SimpleITKIO"
            or config["batch_size"] != 2 or len(dataset["channel_names"]) != 1
            or set(dataset["labels"].values()) != {0, 1} or dataset["file_ending"] != ".nii.gz"):
        raise ValueError("Only the reviewed one-channel, identity-axis binary plans are supported")
    for case in split["train"]:
        with (folder / config["data_identifier"] / f"{case}.pkl").open("rb") as stream:
            locations = pickle.load(stream).get("class_locations", {}).get(1)
        if locations is None or not len(locations):
            raise ValueError("Missing original training foreground metadata: " + case)
    metadata = {}
    for case in split["val"]:
        with (folder / config["data_identifier"] / f"{case}.pkl").open("rb") as stream:
            props = pickle.load(stream)  # Only our integrity-verified preprocessing.
        spacing = list(map(float, props["spacing"]))
        metadata[case] = dict(source=source[case], native_coarse_spacing_mm=max(spacing), native_anisotropy=max(spacing) / min(spacing))
    return folder, plans, config, dataset, split, hashes, metadata


def run(args):
    started = time.monotonic()
    if not math.isfinite(args.notebook_setup_seconds) or args.notebook_setup_seconds < 0:
        raise ValueError("Invalid notebook setup time")
    if not torch.cuda.is_available() or version("nnunetv2") != "2.8.1" or version("batchgeneratorsv2") != "0.3.5":
        raise ValueError("Require CUDA and pinned nnU-Net/batchgenerators")
    output = args.output_root
    if output.exists() or output.resolve().is_relative_to(args.input_root.resolve()):
        raise ValueError("Require a fresh output directory outside immutable input")
    output.mkdir(parents=True)
    args.output_created = True
    folder, plans, config, dataset, split, input_hashes, metadata = inspect_data(args.input_root, args.modality)
    settings = appearance.policy(args.modality)
    workloads = {c: mri_inputs.workload(blosc2.open(str(folder / config["data_identifier"] / f"{c}.b2nd"), mode="r").shape[1:], config["patch_size"]) for c in split["val"]}
    selected = mri_inputs.select_cases(workloads, split["val"])
    execution = execution_scope(args.mode, selected, split)
    source_index = json.loads(Path(__file__).with_name("embedded_source_hashes.json").read_text())
    if any(sha(Path(__file__).with_name(name)) != expected for name, expected in source_index.items()):
        raise ValueError("Embedded source changed")
    binding = dict(source_sha256=source_index, inputs=input_hashes, policy=settings,
                   gpu=torch.cuda.get_device_name(0), visible_gpu_count=torch.cuda.device_count(),
                   versions={p: version(p) for p in ("torch", "nnunetv2", "batchgeneratorsv2", "numpy", "scipy", "nibabel", "blosc2", "SimpleITK")},
                   training_workers=2, export_workers=2, training_gpus=1, stock_sampler=True,
                   inference=dict(mirroring=True, tile_step=.5, gaussian=True, native_probabilities=True, postprocessing="NONE"),
                   full_epochs=100, updates_per_epoch=250, checkpoint="FINAL", resume=False)
    if args.mode == "FULL":
        if any(p is None for p in (args.approval, args.review, args.quota)):
            raise ValueError("FULL requires its own reviewed smoke and executing-account quota snapshot")
        validate_approval(json.loads(args.approval.read_text()), json.loads(args.review.read_text()), binding,
                          split, selected, workloads, args.modality, args.arm, json.loads(args.quota.read_text()))
    qc_hash = training_qc(folder, config, split, settings, output)
    local = output / "nnUNet_preprocessed" / folder.name
    local.mkdir(parents=True)
    for path in folder.iterdir():
        if path.name == "gt_segmentations":
            continue
        if path.is_dir():
            stage_directory(path, local / path.name)
        else:
            shutil.copy2(path, local / path.name)
    # Reference compression occurs ONLY under fresh working output, never input.
    stage_references(folder / "gt_segmentations", local / "gt_segmentations", split["val"], ".nii.gz")
    write_json(output / "frozen_split.json", split)
    write_json(output / "augmentation_policy.json", settings)
    write_json(output / "timing_selection.json", dict(selected_cases=execution["cases"] if args.mode != "FULL" else selected,
               workloads=workloads, selection="geometry_only; ONE_CASE uses the first held-out ID"))
    import nnunetv2
    installed = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/PanSegAIBoundedAppearance.py"
    if installed.exists() and sha(installed) != sha(__file__):
        raise ValueError("Stale trainer: use a fresh saved session")
    shutil.copy2(__file__, installed)
    # The training module is a copy, so only run() reads the embedded index.
    env = dict(os.environ, nnUNet_raw=str(output / "unused_raw"), nnUNet_preprocessed=str(local.parent),
               nnUNet_results=str(output / "nnUNet_results"), nnUNet_compile="true", OMP_NUM_THREADS="2",
               nnUNet_n_proc_DA="2", nnUNet_def_n_proc="2", PYTHONUNBUFFERED="1", MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="0",
               PANSEGAI_AP_MODE=args.mode, PANSEGAI_AP_MODALITY=args.modality, PANSEGAI_AP_ARM=args.arm,
               PANSEGAI_AP_AUDIT=str(output / "augmentation_audit"), PANSEGAI_AP_SPLIT=str(output / "frozen_split.json"),
               PANSEGAI_AP_SELECTION=str(output / "timing_selection.json"), PANSEGAI_AP_TIMING=str(output / "validation_timing.json"))
    number = "901" if args.modality == "CT" else "902"
    command = ["nnUNetv2_train", number, "3d_fullres", "2", "-tr", TRAINER, "-p", "nnUNetPlans", "--npz", "-device", "cuda"]
    setup = args.notebook_setup_seconds + time.monotonic() - started
    if args.mode == "FULL":
        admitted = json.loads(args.approval.read_text())["capacity"]
        if setup + admitted["training_allowance_seconds"] + admitted["validation_allowance_seconds"] + 1800 > BUDGET:
            raise ValueError("Current setup leaves insufficient 10-hour session margin; do not start training")
    write_json(output / "run_intent.json", dict(version=VERSION, mode=args.mode, arm=args.arm, modality=args.modality,
               fold=2, seed=SEED, epochs=execution["epochs"], split=split, binding=binding,
               final_export_cases=execution["cases"], technical_one_case_only=args.mode == "ONE_CASE",
               setup_seconds=setup, command=command, locked_cases_used=0))
    timeout = 3600 if args.mode == "ONE_CASE" else 7200 if args.mode == "SMOKE" else max(1, int(BUDGET - setup - 1800))
    mri_inputs.run_training(command, output / "training.log", env, timeout)
    checkpoints = list((output / "nnUNet_results").rglob("checkpoint_final.pth"))
    if len(checkpoints) != 1:
        raise ValueError("Expected one fresh final checkpoint")
    checkpoint = checkpoints[0]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    epochs = execution["epochs"]
    if (saved.get("current_epoch") != epochs or saved.get("trainer_name") != TRAINER
            or not saved.get("network_weights") or any(not torch.isfinite(t).all() for t in saved["network_weights"].values())):
        raise ValueError("Wrong/incomplete/nonfinite checkpoint")
    del saved
    cases = execution["cases"]
    metrics = evaluation.evaluate(checkpoint.parent / "validation", folder / "gt_segmentations", cases, output)
    audits = [json.loads(line) for p in (output / "augmentation_audit").glob("*.jsonl") for line in p.read_text().splitlines()]
    dataloader_scope = json.loads((checkpoint.parent / "dataloader_scope.json").read_text())
    if (len(audits) < 256 or dataloader_scope["training_cases"] != sorted(split["train"]) or dataloader_scope["validation_cases"] != sorted(split["val"])
            or "BoundedAppearanceTransform" in dataloader_scope["validation_transform"]
            or any(r["labels_sha256_before"] != r["labels_sha256_after"] or r["maximum_absolute_delta"] > r["bound"] + 2e-6 * max(1., r["robust_span"]) for r in audits)
            or (args.arm == "CONTROL" and any(r["actually_applied"] for r in audits))
            or (args.arm == "APPEARANCE" and not any(r["actually_applied"] for r in audits))):
        raise ValueError("Training augmentation/scope audit failed")
    write_json(output / "augmentation_audit_summary.json", dict(decisions=len(audits), applied=sum(r["actually_applied"] for r in audits),
               exhaustive_epoch_or_case_census=False, labels_unchanged=True, validation_unaugmented=True))
    log = (output / "training.log").read_text()
    timings = list(map(float, re.findall(r"Epoch time:\s*([0-9.]+)", log)))
    losses = re.findall(r"(?:train_loss|val_loss)\s+(\S+)", log)
    if len(timings) != epochs or len(losses) != 2 * epochs or not all(math.isfinite(float(v)) for v in [*timings, *losses]):
        raise ValueError("Missing finite epoch/loss records")
    initial = json.loads((checkpoint.parent / "initialisation.json").read_text())
    evidence = dict(status=execution["status"],
                    version=VERSION, mode=args.mode, modality=args.modality, arm=args.arm, fold=2, seed=SEED,
                    epochs=epochs, binding=binding, split=split, validated_cases=cases, workloads=workloads,
                    case_metadata=metadata, locked_cases_used=0, native_exports_verified=True, finite_training_verified=True,
                    augmentation_audit_verified=True, epoch_seconds=timings, initial_state_sha256=initial["initial_state_sha256"],
                    checkpoint_sha256=sha(checkpoint), case_metrics_sha256=sha(output / "case_metrics.csv"), qc_index_sha256=qc_hash,
                    mean_dice=float(np.mean([r["dice"] for r in metrics])), empty_predictions=sum(r["empty_prediction"] for r in metrics),
                    improvement_proven=False, local_or_gpu_test_is_not_generalisation_evidence=True)
    if args.mode == "SMOKE":
        timing = json.loads((output / "validation_timing.json").read_text())
        evidence.update(validation_timing=timing, capacity=mri_inputs.project_capacity(timings, timing, workloads, selected, setup))
    elif args.mode == "ONE_CASE":
        evidence.update(validation_timing=json.loads((output / "validation_timing.json").read_text()),
                        full_admission_eligible=False, limitation="One epoch/held-out case checks execution only; no capacity or accuracy conclusion")
    total = args.notebook_setup_seconds + time.monotonic() - started
    if args.mode == "FULL" and total > BUDGET:
        raise ValueError("Exceeded 10-hour execution acceptance budget")
    evidence["observed_notebook_seconds"] = total
    write_json(output / "experiment_contract.json", evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=["CT", "MRI"], required=True)
    parser.add_argument("--arm", choices=["CONTROL", "APPEARANCE"], required=True)
    parser.add_argument("--mode", choices=["ONE_CASE", "SMOKE", "FULL"], required=True)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--notebook-setup-seconds", type=float, required=True)
    for name in ("approval", "review", "quota"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    def expired(signum, frame):
        raise TimeoutError("Appearance experiment exceeded total 10-hour budget")
    def interrupted(signum, frame):
        # Let run_training's finally/except terminate its separately owned
        # process group; do not leave orphan training after notebook interrupt.
        raise InterruptedError("This notebook's appearance worker was interrupted")
    signal.signal(signal.SIGTERM, interrupted)
    if args.mode == "FULL":
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(max(1, int(BUDGET - args.notebook_setup_seconds)))
    try:
        run(args)
    except BaseException as error:
        if getattr(args, "output_created", False):
            write_json(args.output_root / "failure.json", dict(status="FAILED_NOT_ACCEPTED", error=str(error)))
        raise
