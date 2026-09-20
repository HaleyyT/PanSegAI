"""Inference backend contract and pretrained TotalSegmentator adapter."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Protocol

import nibabel as nib
import numpy as np

from pansegai.inference.model_bundle import OOFCase, ValidatedModelBundle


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


@dataclass(frozen=True)
class NnUNetBackend:
    """One-fold nnU-Net predictor for leakage-safe development OOF demos."""

    bundle: ValidatedModelBundle
    oof_case: OOFCase
    executable: str = "nnUNetv2_predict"

    def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
        if device not in {"cpu", "cuda"}:
            raise ValueError("Device must be 'cpu' or 'cuda'.")
        try:
            import torch
            installed_version = version("nnunetv2")
        except ImportError as exc:
            raise RuntimeError(
                "Could not import the nnU-Net backend. Install the exact nnunetv2 "
                f"version recorded in model_bundle.json. Details: {exc}"
            ) from exc
        if installed_version != self.bundle.nnunet_version:
            raise RuntimeError(
                "Installed nnunetv2 version does not match the trained model bundle: "
                f"{installed_version} != {self.bundle.nnunet_version}"
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
        predictor = (
            str(Path(sys.executable).parent / "nnUNetv2_predict")
            if self.executable == "nnUNetv2_predict"
            else self.executable
        )
        executable = shutil.which(predictor)
        if executable is None:
            raise RuntimeError(f"Could not find nnU-Net predictor executable: {self.executable}")

        with TemporaryDirectory(prefix="pansegai-nnunet-") as directory:
            root = Path(directory)
            input_dir, output_dir = root / "input", root / "output"
            input_dir.mkdir(); output_dir.mkdir()
            input_path = input_dir / f"{self.oof_case.case_id}_0000.nii.gz"
            nib.save(image, input_path)
            command = [
                executable,
                "-i", str(input_dir),
                "-o", str(output_dir),
                "-d", self.bundle.dataset_name,
                "-c", self.bundle.configuration,
                "-f", self.oof_case.fold,
                "-tr", self.bundle.trainer,
                "-p", self.bundle.plans_identifier,
                "-chk", self.bundle.checkpoint_name,
                "-device", device,
            ]
            environment = os.environ.copy()
            environment["nnUNet_results"] = str(self.bundle.results_root)
            try:
                completed = subprocess.run(
                    command,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                details = (exc.stderr or exc.stdout or "no process output")[-4000:]
                raise RuntimeError(
                    f"nnU-Net inference failed with exit code {exc.returncode}: {details}"
                ) from exc
            output_path = output_dir / f"{self.oof_case.case_id}.nii.gz"
            if not output_path.is_file():
                raise RuntimeError(f"nnU-Net did not produce the expected mask: {output_path.name}")
            saved_mask = nib.load(output_path)
            mask = saved_mask.__class__(
                np.asanyarray(saved_mask.dataobj).copy(),
                saved_mask.affine.copy(),
                saved_mask.header.copy(),
            )

        return BackendResult(
            mask=mask,
            provenance={
                "name": "nnunetv2",
                "package_version": installed_version,
                "run_id": self.bundle.run_id,
                "training_git_commit": self.bundle.training_git_commit,
                "training_environment": self.bundle.training_environment,
                "evidence_status": self.bundle.evidence_status,
                "dataset_name": self.bundle.dataset_name,
                "configuration": self.bundle.configuration,
                "trainer": self.bundle.trainer,
                "plans_identifier": self.bundle.plans_identifier,
                "checkpoint_name": self.bundle.checkpoint_name,
                "checkpoint_sha256": self.bundle.fold_checkpoint_hashes[self.oof_case.fold],
                "prediction_fold": self.oof_case.fold,
                "case_id": self.oof_case.case_id,
                "case_role": self.oof_case.role,
                "split_unit_id": self.oof_case.split_unit_id,
                "manifest_status": self.bundle.manifest_status,
                "manifest_sha256": self.bundle.manifest_sha256,
                "source_image_sha256": self.oof_case.source_image_sha256,
                "input_sha256_expected": self.oof_case.derived_image_sha256,
                "reference_sha256_expected": self.bundle.derived_label_hashes[self.oof_case.case_id],
                "plans_sha256": self.bundle.plans_sha256,
                "target_version": self.bundle.target_version,
                "target_mapping": self.bundle.target_mapping,
                "requested_device": device,
                "torch_version": str(torch.__version__),
                "command": command,
                "predictor_stdout_tail": completed.stdout[-2000:],
            },
        )
