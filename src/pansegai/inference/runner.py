"""Validated inference execution and reproducible output publishing."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nibabel as nib
import numpy as np

from pansegai.inference.backends import InferenceBackend
from pansegai.inference.io import load_mri_image, load_ct_image, normalise_label_mask, validate_output_paths


@dataclass(frozen=True)
class RunArtifacts:
    """Paths and metadata produced by a successful inference run."""

    mask_path: Path
    metadata_path: Path
    metadata: dict[str, object]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _code_revision() -> dict[str, object]:
    environment_revision = os.environ.get("PANSEGAI_CODE_REVISION")

    if environment_revision:
        return {"commit": environment_revision, "dirty": None, "source": "environment",}

    repository = next((parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists()), None,)

    if repository is None:
        return {"commit": "unknown", "dirty": None, "source": "unavailable",}

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository, check=True, capture_output=True, text=True, timeout=5,).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=repository, check=True, capture_output=True, text=True, timeout=5,).stdout

    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": None, "source": "unavailable",}

    return {"commit": commit, "dirty": bool(status.strip()), "source": "git",}


def run_inference(input_path: Path, output_path: Path, *, backend: InferenceBackend, device: str, overwrite: bool = False, modality: str = "CT", expected_input_sha256: str | None = None,) -> RunArtifacts:
    """RUn validated inference and publish a mask with provenance JSON."""
    started_at = datetime.now(timezone.utc)
    run_started = perf_counter()

    if modality not in {"CT", "MRI_T2"}:
        raise ValueError("Unsupported inference modality.")
    task = getattr(backend, 'task', None)
    if task in {'total', 'total_mr'} and (task == 'total_mr') != (modality == 'MRI_T2'):
        raise ValueError('TotalSegmentator task does not match the declared input modality.')
    image = load_mri_image(input_path) if modality == "MRI_T2" else load_ct_image(input_path)
    mask_path, metadata_path = validate_output_paths(input_path, output_path, overwrite=overwrite,)
    source_path = input_path.expanduser().resolve()
    input_sha256 = _sha256_file(source_path)
    if expected_input_sha256 is not None and input_sha256 != expected_input_sha256:
        raise ValueError('Input image changed after its modality declaration was checked; inference refused.')

    inference_started = perf_counter()
    backend_result = backend.predict(image, device=device)
    inference_seconds = perf_counter() - inference_started

    mask = normalise_label_mask(backend_result.mask, image, allowed_labels=backend_result.allowed_labels)
    mask_data = np.asanyarray(mask.dataobj)

    suffix = (".nii.gz" if mask_path.name.lower().endswith(".nii.gz") else ".nii")

    with TemporaryDirectory(prefix=".pansegai-", dir=mask_path.parent,) as directory:
        staging_directory = Path(directory)
        staged_mask = staging_directory / f"mask{suffix}"
        staged_metadata = staging_directory / "run.json"

        nib.save(mask, staged_mask)

        saved_mask = nib.load(staged_mask)
        normalise_label_mask(saved_mask, image, allowed_labels=backend_result.allowed_labels)

        if (saved_mask.get_data_dtype() != np.dtype(np.uint8)):
            raise ValueError("Saved mask datatype is not uint8.")

        completed_at = datetime.now(timezone.utc)
        metadata: dict[str, object] = {
            "schema_version": 1,
            "modality": modality,
            "status": "success",
            "network_policy": "PYTHON_NETWORK_DENIED" if os.environ.get('PANSEGAI_OFFLINE_GUARD_ACTIVE') == '1' else "NOT_ENFORCED_BY_THIS_PROCESS",
            "started_at_utc": started_at.isoformat(),
            "completed_at_utc": completed_at.isoformat(),
            "runtime_seconds": {"inference": round(inference_seconds, 6), "total_until_metadata": round(perf_counter() - run_started, 6,),},
            "input": {
                "path": str(source_path),
                "sha256": input_sha256,
                "size_bytes": source_path.stat().st_size,
                "shape": list(image.shape),
                "dtype": str(image.get_data_dtype()),
                "affine": np.asarray(image.affine, dtype=float).tolist(),
                "voxel_spacing": {"values": [float(value) for value in image.header.get_zooms()[:3]], "spatial_unit": image.header.get_xyzt_units()[0],},
                "orientation": list(nib.aff2axcodes(image.affine)),
            },
            "output": {
                "mask_path": str(mask_path),
                "metadata_path": str(metadata_path),
                "sha256": _sha256_file(staged_mask),
                "shape": list(mask.shape),
                "dtype": str(mask.get_data_dtype()),
                "labels": np.unique(mask_data).astype(int).tolist(),
                "foreground_voxels": int(np.count_nonzero(mask_data)),
            },
            "backend": backend_result.provenance,
            "software": {
                "pansegai": version("pansegai"),
                "python": platform.python_version(),
                "nibabel": nib.__version__,
                "numpy": np.__version__,
            },
            "code_revision": _code_revision(),
        }

        with staged_metadata.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, sort_keys=True)
            file.write("\n")

        # Recheck immediately before publishing the completed artifacts
        validate_output_paths(source_path, mask_path, overwrite=overwrite,)
        os.replace(staged_mask, mask_path)
        os.replace(staged_metadata, metadata_path)

    return RunArtifacts(mask_path=mask_path, metadata_path=metadata_path, metadata=metadata,)
