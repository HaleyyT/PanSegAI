"""One bounded MRI acquisition operator, with true-volume halo and label identity.

MRI images are already on the approved Z,Y,X nnU-Net grid. We simulate a modest
additional acquisition loss; we never invent finer detail or edit annotations.
This is a spacing-based surrogate, not a scanner-calibrated MRI forward model.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader

VERSION = "mri_bounded_z_true_halo_v1"
CONTEXT = threading.local()


def native_spacing(properties, transpose):
    values = np.asarray(properties["spacing"], dtype=float)
    # The reviewed MRI recipe is SimpleITK Z,Y,X, with identity transposition.
    # A new dataset/plan requires a new axis audit, not a silent best guess.
    if list(transpose) != [0, 1, 2] or values.shape != (3,):
        raise ValueError("MRI Z-axis provenance requires identity Z,Y,X transposition")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid native MRI spacing")
    return values


def derive_policy(spacing_by_case, training_ids, planned_spacing):
    ids = sorted(training_ids)
    if len(set(ids)) != len(ids) or set(spacing_by_case) != set(ids):
        raise ValueError("Augmentation bounds require exactly the training-fold metadata")
    grid = np.asarray(planned_spacing, dtype=float)
    if grid.shape != (3,) or not np.isfinite(grid).all() or (grid <= 0).any() or np.argmax(grid) != 0:
        raise ValueError("Expected a reviewed anisotropic MRI Z,Y,X grid")
    rows = np.asarray([spacing_by_case[c] for c in ids], dtype=float)
    if rows.shape != (len(ids), 3) or not np.isfinite(rows).all() or (rows <= 0).any():
        raise ValueError("Missing or invalid training acquisition metadata")
    cap = float(min(8.0, np.quantile(np.round(rows[:, 0], 3), .90)))
    if cap <= grid[0] or not np.any(rows[:, 0] < cap):
        raise ValueError("Training data do not support bounded Z acquisition augmentation")
    return {"version": VERSION, "probability": .15, "axis": 0,
            "planned_spacing_mm": grid.tolist(), "cap_mm": cap,
            "max_source_factor": 1.5, "sigma_cap_voxels": .75,
            "training_case_ids": ids, "training_p90_native_z_mm": cap,
            "native_spacing_by_case": {c: list(map(float, spacing_by_case[c])) for c in ids},
            "placement": "Before unchanged dummy-2D spatial transforms; actual-volume halo fetched before crop-edge information is lost",
            "proposal_revision": "Source-halo pre-spatial placement instead of post-2D-to-3D placement; registered before new outcomes",
            "labels_changed": False, "physical_model": "Approximate native-spacing-as-FWHM; not measured slice thickness/PSF"}


def parameters(policy, source_mm, rng, force=False):
    h = float(policy["planned_spacing_mm"][0])
    b = max(float(source_mm), h)
    cap = float(policy["cap_mm"])
    if not all(math.isfinite(x) and x > 0 for x in (h, b, cap)):
        raise ValueError("Non-finite/negative MRI acquisition scale")
    if b >= cap:
        return {"applied": False, "reason": "native_scale_at_or_above_cap", "base_mm": b}
    if not force and rng.random() >= policy["probability"]:
        return {"applied": False, "reason": "probability_skip", "base_mm": b}
    target = float(rng.uniform(b, min(1.5 * b, cap)))
    sigma = min(.75, math.sqrt(max(0., target**2 - b**2)) / (2.355 * h))
    return {"applied": True, "base_mm": b, "target_mm": target, "grid_mm": h,
            "sigma_voxels": sigma, "phase_mm": float(rng.uniform(0., target)),
            "halo_slices": int(math.ceil(3 * sigma + target / h))}


def reflect_indices(indices, length):
    """Reflect only at the real volume boundary, never at the patch boundary."""
    if length < 1:
        raise ValueError("Empty MRI source axis")
    if length == 1:
        return np.zeros_like(indices)
    period = 2 * (length - 1)
    wrapped = np.mod(indices, period)
    return np.where(wrapped < length, wrapped, period - wrapped).astype(int)


def halo_window(data, bbox, halo):
    """Read a local contiguous Blosc2 block, then reflect its true Z boundary.

    X/Y retain nnU-Net's original zero-padding convention. No full-volume
    decompression is needed, and input arrays are never written.
    """
    if len(data.shape) != 4 or len(bbox) != 3 or halo < 1:
        raise ValueError("Expected C,Z,Y,X data, a 3D crop, and positive halo")
    z = np.arange(bbox[0][0] - halo, bbox[0][1] + halo)
    indices = reflect_indices(z, data.shape[1])
    low, high = int(indices.min()), int(indices.max()) + 1
    block = crop_and_pad_nd(data, [[low, high], *bbox[1:]], 0)
    return np.take(block, indices - low, axis=1).astype(np.float32, copy=False)


def sample_z(array, coordinates):
    """Linear interpolation at voxel-centre coordinates; X/Y never resampled."""
    coordinates = np.asarray(coordinates, dtype=float)
    if (not np.isfinite(coordinates).all() or coordinates.min() < -1e-6
            or coordinates.max() > array.shape[1] - 1 + 1e-6):
        raise ValueError("Z interpolation would extrapolate outside the available halo")
    coordinates = np.clip(coordinates, 0, array.shape[1] - 1)
    lower = np.floor(coordinates).astype(int)
    upper = np.minimum(lower + 1, array.shape[1] - 1)
    weight = (coordinates - lower).reshape(1, -1, 1, 1)
    return (np.take(array, lower, axis=1) * (1 - weight)
            + np.take(array, upper, axis=1) * weight).astype(np.float32)


def acquire_patch(data, bbox, params):
    """Blur, sample a random-phase lattice, and restore the original crop grid."""
    if not params["applied"]:
        return crop_and_pad_nd(data, bbox, 0).astype(np.float32, copy=False)
    h, t = params["grid_mm"], params["target_mm"]
    halo = params["halo_slices"]
    array = halo_window(data, bbox, halo)
    start = bbox[0][0] - halo
    sigma = params["sigma_voxels"]
    if sigma > 0:
        array = gaussian_filter1d(array, sigma, axis=1, mode="reflect", truncate=3.)
    # Anchor the lattice in the original preprocessed volume, not at each crop.
    q0 = math.ceil((start * h - params["phase_mm"]) / t)
    q1 = math.floor(((start + array.shape[1] - 1) * h - params["phase_mm"]) / t)
    lattice = (params["phase_mm"] + np.arange(q0, q1 + 1) * t) / h
    if len(lattice) < 2:
        raise ValueError("Insufficient acquisition lattice coverage")
    coarse = sample_z(array, lattice - start)
    wanted = np.arange(bbox[0][0], bbox[0][1])
    result = sample_z(coarse, (wanted - lattice[0]) / (t / h))
    # Preserve stock padding where the NETWORK crop itself lies outside volume.
    result[:, (wanted < 0) | (wanted >= data.shape[1])] = 0
    expected = (data.shape[0], *(b - a for a, b in bbox))
    if result.shape != expected or not np.isfinite(result).all():
        raise ValueError("Acquisition operator broke shape/finite-grid invariants")
    return np.ascontiguousarray(result)


class ContextDataset:
    """Pass source identity/spacing to the loader, without changing sampling."""
    def __init__(self, delegate, policy):
        self.delegate, self.policy = delegate, policy
        self.identifiers = delegate.identifiers

    def __getattr__(self, name):
        delegate = self.__dict__.get("delegate")
        if delegate is None:
            raise AttributeError(name)
        return getattr(delegate, name)

    def load_case(self, identifier):
        if identifier not in self.policy["training_case_ids"]:
            raise ValueError("Held-out/unknown case entered training augmentation")
        loaded = self.delegate.load_case(identifier)
        spacing = native_spacing(loaded[3], [0, 1, 2])
        if not np.allclose(spacing, self.policy["native_spacing_by_case"][identifier], atol=1e-6):
            raise ValueError("Case properties differ from the bound training acquisition metadata")
        CONTEXT.value = {"case_id": identifier, "data": loaded[0], "spacing": spacing.tolist()}
        return loaded


class ContextLoader(nnUNetDataLoader):
    def get_bbox(self, *args, **kwargs):
        lower, upper = super().get_bbox(*args, **kwargs)
        CONTEXT.value["bbox"] = [[int(a), int(b)] for a, b in zip(lower, upper)]
        return lower, upper


class SourceHaloZTransform(ImageOnlyTransform):
    """Independent augmentation RNG; segmentation is never passed to sampling."""
    def __init__(self, policy, arm, seed, audit_root):
        super().__init__()
        self.policy, self.arm, self.seed = policy, arm, int(seed)
        self.audit_root = str(audit_root)
        self.rng = None
        self.count = 0

    def _apply_to_image(self, image, **kwargs):
        context = getattr(CONTEXT, "value", None)
        if not context or context["case_id"] not in self.policy["training_case_ids"] or "bbox" not in context:
            raise ValueError("Missing training-only case/crop context")
        if image.ndim != 4 or image.device.type != "cpu":
            raise ValueError("Apply acquisition before dummy-2D conversion on CPU C,Z,Y,X patches")
        if self.rng is None:
            # Configured worker NumPy seeds differ; reading state does not draw
            # from sampling/stock augmentation RNG. Both arms remain matched.
            state = np.random.get_state()[1].tobytes()
            derived = int.from_bytes(hashlib.sha256(state + str(self.seed).encode()).digest()[:8], "little")
            self.rng = np.random.default_rng(derived)
        params = parameters(self.policy, context["spacing"][0], self.rng)
        applied = self.arm == "Z_ACQUISITION" and params["applied"]
        result = torch.from_numpy(acquire_patch(context["data"], context["bbox"], params)) if applied else image
        if result.shape != image.shape or not torch.isfinite(result).all():
            raise ValueError("Training acquisition changed tensor shape or produced non-finite values")
        if self.count < 256:
            root = Path(self.audit_root)
            root.mkdir(exist_ok=True, parents=True)
            row = {"case_id": context["case_id"], "native_spacing_mm": context["spacing"],
                   "bbox": context["bbox"], "shape": list(image.shape), "arm": self.arm,
                   "actually_applied": applied, "eligible": params.get("reason") != "native_scale_at_or_above_cap",
                   "parameters": params, "segmentation_operator": "IDENTITY",
                   "stock_rng_not_advanced_by_operator": True}
            with (root / f"worker_{os.getpid()}.jsonl").open("a") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        self.count += 1
        return result
