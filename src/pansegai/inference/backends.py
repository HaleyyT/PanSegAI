"""Inference backend contract and pretrained inference adapters."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import nibabel as nib
import numpy as np

from pansegai.inference.cancellation import RunCancellation


NiftiImage = nib.Nifti1Image | nib.Nifti2Image


def choose_device(requested: str, *, allow_mps: bool) -> str:
    """Resolve CUDA, Apple Metal/MPS, or CPU for a single-case demo."""
    if requested not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("Device must be 'auto', 'cpu', 'cuda' or 'mps'.")
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Device selection requires PyTorch. Install the selected inference extra.") from exc

    cuda_available = torch.cuda.is_available()
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = bool(allow_mps and mps_backend and mps_backend.is_available())
    if requested == "cuda":
        if not cuda_available:
            raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device. "
                "Choose --device cpu, or install CUDA-enabled PyTorch and a compatible NVIDIA driver. "
                "See the client CLI installation guide; the same PanSegAI package supports both devices.")
        return "cuda"
    if requested == "mps":
        if not allow_mps:
            raise ValueError("This backend does not support MPS; use 'cpu' or 'cuda'.")
        if not mps_available:
            raise RuntimeError(
                "MPS was requested, but PyTorch cannot access Apple Metal on this machine. "
                "Use a native Apple-Silicon PyTorch environment, or choose --device cpu."
            )
        return "mps"
    if cuda_available:
        return "cuda"
    if mps_available:
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class BackendResult:
    """A predicted mask and backend information for provenance."""

    mask: NiftiImage
    provenance: dict[str, object]
    allowed_labels: frozenset[int] = frozenset({0, 1})


class InferenceBackend(Protocol):
    """Interface that future trained-checkpoint adapters can implement."""

    def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
        """Predict a contract-defined label map on the input image's grid."""
        ...


@dataclass(frozen=True)
class TotalSegmentatorBackend:
    """Pancreas prediction using the explicitly selected upstream CT/MRI task."""

    fast: bool = False
    cancellation: RunCancellation | None = None
    task: str = 'total'

    def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
        if self.task not in {'total', 'total_mr'}:
            raise ValueError('TotalSegmentator task must be total (CT) or total_mr (MRI).')
        if self.task == 'total_mr' and self.fast:
            raise ValueError('MRI review uses standard-resolution total_mr with full-scan inference; --fast is not part of this binding.')
        if device not in {"cpu", "cuda"}:
            raise ValueError("TotalSegmentator supports only 'cpu' or 'cuda'; use nnU-Net for 'mps'.")

        if self.cancellation is not None:
            with TemporaryDirectory(prefix="pansegai-ts-worker-") as directory:
                root = Path(directory)
                nib.save(image, root / "image.nii.gz")
                args = [sys.executable, "-m", "pansegai.inference.total_worker", str(root), device]
                if self.task == 'total_mr':
                    args.extend(['--task', 'total_mr'])
                if self.fast:
                    args.append("--fast")
                try:
                    self.cancellation.run(args, env=os.environ.copy())
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError("TotalSegmentator worker failed: " + (exc.stderr or exc.stdout or str(exc))[-3000:]) from exc
                self.cancellation.check()
                saved = nib.load(root / "mask.nii.gz")
                mask = saved.__class__(np.asanyarray(saved.dataobj).copy(), saved.affine.copy(), saved.header.copy())
                return BackendResult(mask, json.loads((root / "backend.json").read_text()))

        # Load optional dependencies only when prediction is requested.
        try:
            import torch
            from totalsegmentator.python_api import totalsegmentator

            backend_version = version("TotalSegmentator")

        except ImportError as exc:
            raise RuntimeError("Could not import the TotalSegmentator backend. " "Install it with: python -m pip install -e '.[inference]'. " f"Details: {exc}") from exc

        if backend_version != "2.18.0":
            raise RuntimeError(f"TotalSegmentator 2.18.0 is required; installed version is {backend_version}.")

        if ((device == "cuda") and (not torch.cuda.is_available())):
            raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device. Check the GPU environment or select --device cpu.")

        # TotalSegmentator calls its CUDA device option 'gpu'.
        api_device = "gpu" if (device == "cuda") else "cpu"
        settings = {"task": self.task, "roi_subset": None if self.task == 'total_mr' else ["pancreas"], "fast": self.fast, "fastest": False, "ml": False, "device": api_device, "robust_crop": False, "preview": False, "statistics": False, "nr_thr_resamp": 1, "nr_thr_saving": 1,}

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

        return BackendResult(mask=mask, provenance={"name": "totalsegmentator", "package_version": backend_version, "model": f"TotalSegmentator/{self.task}", "modality": "MRI_T2" if self.task == 'total_mr' else "CT", "weights_source": "upstream_pretrained", "requested_device": device, "torch_version": str(torch.__version__), "settings": settings,},)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class NNUNetV2Backend:
    """Run one verified nnU-Net v2 checkpoint exported by the frozen workflow.

    The bundle is deliberately self-describing: its fold contract fixes the
    target mapping, dataset ID, trainer, configuration and checkpoint digest.
    This is a demonstration adapter, not a clinical deployment interface.
    """

    bundle_root: Path
    checkpoint: str = "checkpoint_final.pth"
    demo_case_id: str | None = None
    preprocessing_workers: int = 1
    export_workers: int = 1
    disable_tta: bool = False
    cancellation: RunCancellation | None = None

    def _load_contract(self) -> tuple[dict[str, object], Path, Path]:
        root = self.bundle_root.expanduser().resolve()
        contract_path = root / "fold_2_run_contract.json"
        if not contract_path.is_file():
            raise ValueError(
                "nnU-Net model bundle must contain fold_2_run_contract.json: "
                f"{contract_path}"
            )

        try:
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid nnU-Net run contract: {contract_path}: {exc}") from exc

        required = {
            "status", "run_scope", "fold", "target_mapping", "dataset_id",
            "trainer", "configuration", "plans_identifier", "checkpoint_relative_path",
            "checkpoint_final_sha256", "validation_relative_path", "validation_prediction_count",
        }
        missing = sorted(required.difference(contract))
        if missing:
            raise ValueError(f"nnU-Net run contract is missing fields: {', '.join(missing)}.")
        if contract["status"] != "PASS" or contract["run_scope"] != "FROZEN_DEVELOPMENT_OOF_FOLD":
            raise ValueError("The nnU-Net bundle is not a passed frozen-development fold run.")
        if contract["fold"] != 2:
            raise ValueError("This demo adapter accepts the supplied fold-2 model bundle only.")

        final_checkpoint = root / str(contract["checkpoint_relative_path"])
        if not final_checkpoint.is_file():
            raise ValueError(f"Contract checkpoint is missing: {final_checkpoint}")
        if _sha256_file(final_checkpoint) != contract["checkpoint_final_sha256"]:
            raise ValueError("nnU-Net checkpoint SHA-256 does not match its frozen run contract.")

        checkpoint_path = final_checkpoint.with_name(self.checkpoint)
        if not checkpoint_path.is_file():
            raise ValueError(f"Requested checkpoint is missing: {checkpoint_path}")
        if self.checkpoint != "checkpoint_final.pth":
            raise ValueError("Only checkpoint_final.pth is accepted for this reproducible demo.")

        validation_dir = root / str(contract["validation_relative_path"])
        predictions = sorted(validation_dir.glob("*.nii.gz"))
        if len(predictions) != int(contract["validation_prediction_count"]):
            raise ValueError("Validation prediction count does not match the frozen run contract.")
        if self.demo_case_id is not None:
            expected_prediction = validation_dir / f"{self.demo_case_id}.nii.gz"
            if not expected_prediction.is_file():
                raise ValueError(
                    f"Demo case {self.demo_case_id!r} is not a fold-2 validation case in this model bundle."
                )

        mapping = contract["target_mapping"]
        if mapping != {"0":0,"1":1,"2":1}:
            raise ValueError('CT deployment requires the client-agreed whole-pancreas union: 0->0, 1->1, 2->1. Parenchyma-only and separate tumour outputs are unsupported.')
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("The nnU-Net target mapping must be a non-empty JSON object.")
        labels = {int(value) for value in mapping.values()}
        if 0 not in labels or any(label < 0 or label > 255 for label in labels):
            raise ValueError("The nnU-Net target mapping must contain uint8 background label 0.")

        return contract, root, checkpoint_path

    def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError("Device must be 'cpu', 'cuda' or 'mps'.")
        if self.preprocessing_workers < 1 or self.export_workers < 1:
            raise ValueError("nnU-Net worker counts must both be at least one.")
        contract, root, checkpoint_path = self._load_contract()
        # Console scripts installed by ``python -m pip`` live beside that
        # interpreter. This fallback lets ``.venv/bin/pansegai`` work even
        # when the virtual environment's bin directory is not on ``PATH``.
        command = shutil.which("nnUNetv2_predict")
        if command is None:
            # Do not resolve the venv's ``python`` symlink: resolving it would
            # point at the system interpreter and skip ``.venv/bin``.
            candidate = Path(sys.executable).parent / "nnUNetv2_predict"
            command = str(candidate) if candidate.is_file() else None
        if command is None:
            raise RuntimeError(
                "nnUNetv2_predict is not available. Install nnunetv2==2.8.1 in the active Python "
                "environment before running the live demonstration."
            )

        if device == "cuda":
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("CUDA nnU-Net inference requires a CUDA-enabled PyTorch installation.") from exc
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
        elif device == "mps":
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("MPS nnU-Net inference requires a PyTorch installation with MPS support.") from exc
            if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
                raise RuntimeError(
                    "MPS was requested, but PyTorch cannot access Apple Metal on this machine. "
                    "Use a native Apple-Silicon PyTorch environment, or run the CUDA Kaggle demo."
                )

        dataset_directory = checkpoint_path.parents[2]
        model_directory = checkpoint_path.parent.parent
        dataset_json = model_directory / "dataset.json"
        plans_json = model_directory / "plans.json"
        if not dataset_json.is_file() or not plans_json.is_file():
            raise ValueError("The nnU-Net model directory must include dataset.json and plans.json.")

        with TemporaryDirectory(prefix="pansegai-nnunet-") as directory:
            work = Path(directory)
            input_dir = work / "input"
            output_dir = work / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            case_id = "pansegai_demo"
            nib.save(image, input_dir / f"{case_id}_0000.nii.gz")

            environment = os.environ.copy()
            environment["nnUNet_results"] = str(root)
            if device == "mps":
                # Some 3D operations still lack MPS kernels. Keep the fallback
                # explicit for a one-case Mac demo instead of crashing mid-run.
                environment["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
            args = [
                command, "-i", str(input_dir), "-o", str(output_dir),
                "-d", str(contract["dataset_id"]), "-c", str(contract["configuration"]),
                "-f", str(contract["fold"]), "-tr", str(contract["trainer"]),
                "-p", str(contract["plans_identifier"]), "-chk", checkpoint_path.name,
                "-device", device,
                "-npp", str(self.preprocessing_workers),
                "-nps", str(self.export_workers),
            ]
            if self.disable_tta:
                args.append("--disable_tta")
            sequential_io = (
                device == "cpu" and self.preprocessing_workers == 1 and self.export_workers == 1
            )
            if sequential_io:
                # Upstream's parallel iterator needs a multiprocessing.Manager
                # socket even with one worker. Its sequential API uses the same
                # preprocessing, prediction and native-grid export without it.
                args = [
                    sys.executable, "-m", "pansegai.inference.sequential_worker",
                    *args[1:], "--model-folder", str(model_directory),
                ]
            try:
                if self.cancellation is None:
                    subprocess.run(args, check=True, capture_output=True, text=True, env=environment)
                else:
                    self.cancellation.run(args, env=environment)
            except subprocess.CalledProcessError as exc:
                detail = (exc.stderr or exc.stdout or "no diagnostic output").strip()
                raise RuntimeError(f"nnU-Net prediction failed: {detail[-1500:]}") from exc

            prediction_path = output_dir / f"{case_id}.nii.gz"
            if not prediction_path.is_file():
                raise RuntimeError("nnU-Net completed without producing the expected NIfTI prediction.")
            saved_mask = nib.load(prediction_path)
            mask = saved_mask.__class__(
                np.asanyarray(saved_mask.dataobj).copy(), saved_mask.affine.copy(), saved_mask.header.copy()
            )

        labels = frozenset(int(value) for value in dict(contract["target_mapping"]).values())
        return BackendResult(
            mask=mask,
            allowed_labels=labels,
            provenance={
                "name": "nnunetv2",
                "model": f"frozen_development_fold_{contract['fold']}",
                "modality": contract.get("modality", "CT"),
                "bundle_root": str(root),
                "run_contract": str(self.bundle_root / ("mri_review_contract.json" if contract.get("modality") == "MRI_T2" else "fold_2_run_contract.json")),
                "target_mapping_version": contract.get("target_mapping_version"),
                "target_mapping": contract["target_mapping"],
                "dataset_id": contract["dataset_id"],
                "trainer": contract["trainer"],
                "configuration": contract["configuration"],
                "fold": contract["fold"],
                "checkpoint": checkpoint_path.name,
                "checkpoint_sha256": contract["checkpoint_final_sha256"],
                "requested_device": device,
                "preprocessing_workers": self.preprocessing_workers,
                "export_workers": self.export_workers,
                "io_execution": "upstream_sequential" if sequential_io else "upstream_multiprocessing",
                "mps_cpu_fallback_enabled": device == "mps",
                "test_time_augmentation_enabled": not self.disable_tta,
                "warning": "Development review checkpoint; not a locked-test or final release result.",
                "demo_case_id": self.demo_case_id,
            },
        )
