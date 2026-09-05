"""Inference backend contract and pretrained TotalSegmentator adapter."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import nibabel as nib
import numpy as np


NiftiImage = nib.Nifti1Image | nib.Nifti2Image


@dataclass(frozen=True)
class BackendResult:
    """A predicted mask and backend information for provenance."""

    mask: NiftiImage
    provenance: dict[str, object]


class InferenceBackend(Protocol):
    """Interface that future trained-checkpoint adapters can implement."""

    def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
        """Predict a binary pancreas mask on the input image's grid."""
        ...


@dataclass(frozen=True)
class TotalSegmentatorBackend:
    """Pancreas prediction using upstream pretrained CT weights."""

    fast: bool = False

    def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
        if device not in {"cpu", "cuda"}:
            raise ValueError("Device must be 'cpu' or 'cuda'.")

        # Load optional dependencies only when prediction is requested.
        try:
            import torch
            from totalsegmentator.python_api import totalsegmentator

            backend_version = version("TotalSegmentator")

        except ImportError as exc:
            raise RuntimeError("Could not import the TotalSegmentator backend. " "Install it with: python -m pip install -e '.[inference]'. " f"Details: {exc}") from exc

        if ((device == "cuda") and (not torch.cuda.is_available())):
            raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device. Check the GPU environment or select --device cpu.")

        # TotalSegmentator calls its CUDA device option 'gpu'.
        api_device = "gpu" if (device == "cuda") else "cpu"
        settings = {"task": "total", "roi_subset": ["pancreas"], "fast": self.fast, "fastest": False, "ml": False, "device": api_device, "robust_crop": False, "preview": False, "statistics": False, "nr_thr_resamp": 1, "nr_thr_saving": 1,}

        with TemporaryDirectory(prefix="pansegai-totalseg-") as directory:
            output_dir = Path(directory)

            try:
                totalsegmentator(input=image, output=output_dir, **settings,)

            except SystemExit as exc:
                raise RuntimeError("TotalSegmentator exited before completing inference " f"(exit code: {exc.code}).") from exc

            mask_path = output_dir / "pancreas.nii.gz"

            if not mask_path.is_file():
                raise RuntimeError("TotalSegmentator did not produce pancreas.nii.gz.")

            saved_mask = nib.load(mask_path)

            # Load the mask into memory before removing its temporary file.
            mask = saved_mask.__class__(np.asanyarray(saved_mask.dataobj).copy(), saved_mask.affine.copy(), saved_mask.header.copy(),)

        return BackendResult(mask=mask, provenance={"name": "totalsegmentator", "package_version": backend_version, "model": "TotalSegmentator/total", "weights_source": "upstream_pretrained", "requested_device": device, "torch_version": str(torch.__version__), "settings": settings,},)
