"""Experimental, bounded slice-wise random-convolution residual (not scanner simulation).

Original implementation, inspired by random-convolution domain randomisation;
not a reproduction of Scholz et al. No external data or pretrained parameters.
Geometry and labels are not resampled. Only valid, non-padding image interiors
can change. The conservative bounds are engineering hypotheses, not optima.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

VERSION = "bounded_appearance_v1"


def policy(modality):
    if modality not in ("CT", "MRI"):
        raise ValueError("Expected CT or MRI")
    return dict(version=VERSION, modality=modality,
                probability=.10 if modality == "CT" else .15,
                alpha_min=.05, alpha_max=.15, maximum_delta_fraction=.10,
                robust_percentiles=[1, 99], percentile_sample_limit=65536,
                kernel=[1, 3, 3], layers=2, padding_exclusion_radius=2,
                label_aware=False, scanner_simulation=False,
                stock_augmentations_retained=True)


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def augment(image, segmentation, settings, generator, force=False, enabled=True):
    """Return a new CPU CZYX tensor and bounded operator diagnostics.

    The segmentation is used ONLY as a padding-validity mask (>=0), never to
    select pancreas or foreground/background intensities. A 2-pixel erosion
    excludes the full two-layer receptive field near spatial padding/edges.
    Kernels are shared across Z slices but never mix slices. Quantiles use a
    deterministic subsample for CPU cost, with the resulting bound audited.
    """
    if (image.device.type != "cpu" or image.ndim != 4 or image.shape[0] != 1
            or image.dtype != torch.float32 or segmentation.shape != image.shape
            or not torch.isfinite(image).all() or not torch.isfinite(segmentation).all()
            or not set(torch.unique(segmentation).tolist()).issubset({-1, 0, 1})):
        raise ValueError("Require finite, one-channel CPU float32 CZYX image and -1/0/1 segmentation")
    # Draw local randomness even for CONTROL; never advance the stock/global RNG.
    draw = float(torch.rand((), generator=generator))
    alpha = float(torch.empty(()).uniform_(settings["alpha_min"], settings["alpha_max"], generator=generator))
    kernels = [torch.randn((1, 1, 3, 3), generator=generator) / 3 for _ in range(2)]
    record = dict(selected=force or draw < settings["probability"], actually_applied=False,
                  alpha=alpha, robust_span=0., maximum_absolute_delta=0., bound=0.,
                  reason="CONTROL" if not enabled else "probability_skip")
    result = image.clone()
    if not enabled or not record["selected"]:
        return result, record
    valid = segmentation[0] >= 0
    # Z is batch, not convolution depth: coarse-axis anatomy is not degraded.
    support = F.avg_pool2d(valid.float().unsqueeze(1), 5, stride=1, padding=2)[:, 0] == 1
    values = image[0][valid]
    if values.numel() < 32 or not support.any():
        record["reason"] = "insufficient_valid_support"
        return result, record
    stride = max(1, (values.numel() + settings["percentile_sample_limit"] - 1)
                 // settings["percentile_sample_limit"])
    low, high = torch.quantile(values[::stride], torch.tensor([.01, .99]))
    span = float(high - low)
    if not np.isfinite(span) or span <= 1e-6:
        record["reason"] = "constant_or_near_constant_patch"
        return result, record
    x = ((image[0] - low) / span).unsqueeze(1)
    y = F.leaky_relu(F.conv2d(x, kernels[0], padding=1), negative_slope=.1)
    y = F.conv2d(y, kernels[1], padding=1)[:, 0]
    interior = y[support]
    scale = interior.std(unbiased=False)
    if float(scale) <= 1e-6:
        record["reason"] = "degenerate_random_filter"
        return result, record
    # Match first two moments only to keep residual strength interpretable.
    original = image[0][support]
    stylised = (y - interior.mean()) / scale * original.std(unbiased=False) + original.mean()
    bound = settings["maximum_delta_fraction"] * span
    delta = (alpha * (stylised - image[0])).clamp(-bound, bound)
    result[0][support] = (image[0] + delta).clamp(values.min(), values.max())[support]
    maximum = float((result - image).abs().max())
    if not torch.isfinite(result).all() or maximum > bound + 2e-6 * max(1., span):
        raise ValueError("Appearance bound/finite invariant failed")
    record.update(actually_applied=maximum > 0, robust_span=span,
                  maximum_absolute_delta=maximum, bound=bound, reason="applied")
    return result, record


class BoundedAppearanceTransform:
    """nnU-Net transform callable; worker-local RNG and bounded prefetch audit."""
    def __init__(self, settings, arm, seed, audit_root=None):
        if arm not in ("CONTROL", "APPEARANCE"):
            raise ValueError("Unknown augmentation arm")
        self.settings, self.arm, self.seed = settings, arm, seed
        self.audit_root = Path(audit_root) if audit_root else None
        self.pid, self.generator, self.count = None, None, 0

    def __call__(self, **data):
        if self.pid != os.getpid():
            # Worker numpy state is set by the fixed augmenter seeds. Reading it
            # does not consume it. PID names files only; it never seeds results.
            state = np.random.get_state()
            stream = hashlib.sha256(state[1].tobytes() + str(state[2]).encode()).digest()
            self.stream_seed = (int.from_bytes(stream[:8], "little") ^ self.seed) % (2**63 - 1)
            self.generator = torch.Generator().manual_seed(self.stream_seed)
            self.pid, self.count = os.getpid(), 0
        before = tensor_hash(data["segmentation"])
        result, record = augment(data["image"], data["segmentation"], self.settings,
                                 self.generator, enabled=self.arm == "APPEARANCE")
        after = tensor_hash(data["segmentation"])
        if before != after:
            raise ValueError("Image-only augmentation changed labels")
        data["image"] = result
        if self.audit_root and self.count < 256:
            self.audit_root.mkdir(parents=True, exist_ok=True)
            record.update(arm=self.arm, decision=self.count, worker_seed=self.stream_seed,
                          labels_sha256_before=before, labels_sha256_after=after,
                          scope="training_transform_only; first 256 decisions per worker including prefetch")
            with (self.audit_root / f"worker_{self.pid}.jsonl").open("a") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
        self.count += 1
        return data
