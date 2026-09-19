"""Atomic single-case client-demo evidence generation."""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np

from pansegai.evaluation.generalisation import hd95_mm
from pansegai.evaluation.metrics import dice_score, false_positive_volume_mm3
from pansegai.inference.backends import InferenceBackend
from pansegai.inference.io import load_ct_image
from pansegai.inference.model_bundle import TARGET_MAPPING, TARGET_VERSION, sha256_file
from pansegai.inference.runner import run_inference
from pansegai.evaluation.geometry import validate_nifti_geometry


@dataclass(frozen=True)
class DemoArtifacts:
    output_dir: Path
    prediction_path: Path
    metadata_path: Path
    metrics_path: Path
    evidence_zip_path: Path
    metrics: dict[str, Any]


def _binary_reference(path: Path, image: nib.Nifti1Image | nib.Nifti2Image) -> tuple[nib.Nifti1Image | nib.Nifti2Image, np.ndarray]:
    try:
        reference = nib.load(str(path.expanduser().resolve()))
    except Exception as exc:
        raise ValueError(f"Could not read parenchyma reference mask: {path}: {exc}") from exc
    validate_nifti_geometry(reference, image)
    data = np.asanyarray(reference.dataobj)
    if not np.isfinite(data).all() or not np.isin(np.unique(data), [0, 1]).all():
        raise ValueError(
            "Demo reference must be the derived binary parenchyma mask with labels 0 and 1; "
            "do not supply the raw MSD multiclass mask."
        )
    binary = np.asarray(data, dtype=bool)
    if not binary.any():
        raise ValueError("Demo reference contains no pancreatic parenchyma foreground")
    return reference, binary


def deterministic_demo_slices(reference: np.ndarray) -> dict[str, list[int]]:
    """Choose fixed views from reference extent without inspecting model quality."""
    foreground = np.argwhere(np.asarray(reference, dtype=bool))
    if foreground.size == 0:
        raise ValueError("Cannot select demo slices from an empty reference")
    lower, upper = foreground.min(axis=0), foreground.max(axis=0)
    axial = [
        int(np.floor(lower[2] + fraction * (upper[2] - lower[2]) + 0.5))
        for fraction in (.1, .3, .5, .7, .9)
    ]
    centre = np.rint(np.median(foreground, axis=0)).astype(int)
    return {"axial": axial, "coronal": [int(centre[1])], "sagittal": [int(centre[0])]}


def _display_limits(image: np.ndarray) -> tuple[float, float]:
    finite = image[np.isfinite(image)]
    if not finite.size:
        return 0.0, 1.0
    low, high = np.percentile(finite, (1, 99))
    return float(low), float(high if high > low else low + 1.0)


def _slice(array: np.ndarray, axis: int, index: int) -> np.ndarray:
    return np.take(array, index, axis=axis).T


def _draw_panel(
    panel: Any,
    image: np.ndarray,
    reference: np.ndarray,
    prediction: np.ndarray,
    *,
    axis: int,
    index: int,
    limits: tuple[float, float],
) -> None:
    image_slice = _slice(image, axis, index)
    reference_slice = _slice(reference, axis, index)
    prediction_slice = _slice(prediction, axis, index)
    panel.imshow(image_slice, cmap="gray", origin="lower", vmin=limits[0], vmax=limits[1])
    if reference_slice.any():
        panel.contour(reference_slice.astype(float), levels=[0.5], colors=["#39d353"], linewidths=1.3)
    if prediction_slice.any():
        panel.contour(prediction_slice.astype(float), levels=[0.5], colors=["#ff4d4f"], linewidths=1.1)
    panel.set_title(f"index {index}")
    panel.axis("off")


def render_demo_overlays(
    image: np.ndarray,
    reference: np.ndarray,
    prediction: np.ndarray,
    *,
    case_id: str,
    fold: str,
    metrics: dict[str, Any],
    output_dir: Path,
) -> dict[str, list[int]]:
    """Render five axial slices plus fixed coronal and sagittal views."""
    selected = deterministic_demo_slices(reference)
    limits = _display_limits(image)
    legend = [
        Line2D([0], [0], color="#39d353", label="Reference parenchyma"),
        Line2D([0], [0], color="#ff4d4f", label="nnU-Net prediction"),
    ]
    title = (
        f"{case_id} | OOF fold {fold} | {TARGET_VERSION} | "
        f"Dice {metrics['dice']:.4f} | HD95 {metrics['hd95_mm_display']}"
    )

    figure, axes = plt.subplots(1, 5, figsize=(18, 4.3))
    for panel, index in zip(axes, selected["axial"], strict=True):
        _draw_panel(panel, image, reference, prediction, axis=2, index=index, limits=limits)
    figure.suptitle(title)
    figure.legend(handles=legend, loc="lower center", ncol=2)
    figure.tight_layout(rect=(0, 0.08, 1, 0.95))
    figure.savefig(output_dir / "overlay_axial.png", dpi=160, bbox_inches="tight")
    plt.close(figure)

    for name, axis in (("coronal", 1), ("sagittal", 0)):
        figure, panel = plt.subplots(1, 1, figsize=(7, 6))
        _draw_panel(
            panel, image, reference, prediction,
            axis=axis, index=selected[name][0], limits=limits,
        )
        figure.suptitle(title)
        figure.legend(handles=legend, loc="lower center", ncol=2)
        figure.tight_layout(rect=(0, 0.08, 1, 0.95))
        figure.savefig(output_dir / f"overlay_{name}.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
    return selected


def run_demo(
    input_path: Path,
    reference_path: Path,
    output_dir: Path,
    *,
    backend: InferenceBackend,
    device: str,
) -> DemoArtifacts:
    """Run inference and atomically publish a complete single-case evidence pack."""
    destination = output_dir.expanduser().absolute()
    if destination.exists():
        raise ValueError(f"Demo output directory already exists: {destination}")
    if not destination.parent.is_dir():
        raise ValueError(f"Create the demo output parent directory first: {destination.parent}")
    image = load_ct_image(input_path)
    case_id = getattr(getattr(backend, "oof_case", None), "case_id", "")
    expected_input_hash = getattr(
        getattr(backend, "bundle", None), "derived_image_hashes", {}
    ).get(case_id)
    observed_input_hash = sha256_file(input_path.expanduser().resolve())
    if expected_input_hash and observed_input_hash != expected_input_hash:
        raise ValueError("Input image hash does not match the derived-image evidence in the model bundle")
    reference, reference_data = _binary_reference(reference_path, image)
    expected_reference_hash = getattr(
        getattr(backend, "bundle", None), "derived_label_hashes", {}
    ).get(case_id)
    observed_reference_hash = sha256_file(reference_path.expanduser().resolve())
    if expected_reference_hash and observed_reference_hash != expected_reference_hash:
        raise ValueError("Reference mask hash does not match the derived-label evidence in the model bundle")

    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        prediction_path = staging / "prediction.nii.gz"
        run = run_inference(input_path, prediction_path, backend=backend, device=device)
        prediction_image = nib.load(str(run.mask_path))
        validate_nifti_geometry(prediction_image, reference)
        prediction_data = np.asarray(prediction_image.dataobj, dtype=bool)
        spacing = tuple(float(value) for value in reference.header.get_zooms()[:3])
        hd95 = hd95_mm(prediction_data, reference_data, spacing)
        fp_mm3 = false_positive_volume_mm3(prediction_data, reference_data, spacing)
        voxel_volume_mm3 = float(np.prod(spacing))
        backend_provenance = run.metadata.get("backend", {})
        metrics: dict[str, Any] = {
            "schema_version": 1,
            "case_count": 1,
            "case_id": backend_provenance.get("case_id", "UNKNOWN"),
            "role": backend_provenance.get("case_role", "UNKNOWN"),
            "prediction_fold": backend_provenance.get("prediction_fold", "UNKNOWN"),
            "target_version": TARGET_VERSION,
            "target_mapping": TARGET_MAPPING,
            "dice": float(dice_score(prediction_data, reference_data)),
            "hd95_mm": float(hd95) if np.isfinite(hd95) else None,
            "hd95_mm_display": f"{hd95:.2f} mm" if np.isfinite(hd95) else "undefined",
            "false_positive_volume_mm3": float(fp_mm3),
            "false_positive_volume_ml": float(fp_mm3 / 1000.0),
            "prediction_foreground_volume_ml": float(prediction_data.sum() * voxel_volume_mm3 / 1000.0),
            "reference_foreground_volume_ml": float(reference_data.sum() * voxel_volume_mm3 / 1000.0),
            "prediction_empty": not bool(prediction_data.any()),
            "reference_sha256": observed_reference_hash,
        }
        selected = render_demo_overlays(
            np.asanyarray(image.dataobj), reference_data, prediction_data,
            case_id=str(metrics["case_id"]), fold=str(metrics["prediction_fold"]),
            metrics=metrics, output_dir=staging,
        )
        metrics["display_slices"] = selected
        (staging / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

        run_metadata_path = staging / "run_metadata.json"
        metadata = dict(run.metadata)
        metadata["output"] = dict(metadata["output"])
        metadata["output"]["mask_path"] = str(destination / "prediction.nii.gz")
        metadata["output"]["metadata_path"] = str(destination / "run_metadata.json")
        metadata["demo"] = {
            "purpose": "DEVELOPMENT_OOF_DEMO",
            "metrics_path": str(destination / "metrics.json"),
            "reference_sha256": metrics["reference_sha256"],
            "display_slices": selected,
        }
        run_metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        run.metadata_path.unlink()

        summary = f"""# PanSegAI development OOF demonstration

- Case: `{metrics['case_id']}`
- Role: `{metrics['role']}`
- Prediction fold: `{metrics['prediction_fold']}`
- Target: `{TARGET_VERSION}` (`0→0, 1→1, 2→0` in the immutable MSD source labels)
- Evidence status: `{backend_provenance.get('evidence_status', 'UNKNOWN')}`
- Dice: `{metrics['dice']:.4f}`
- HD95: `{metrics['hd95_mm_display']}`
- False-positive volume: `{metrics['false_positive_volume_ml']:.4f} mL`
- Case count: `n=1`

This is a development out-of-fold demonstration. It is not locked-test,
external-generalisation or clinical-validation evidence.
"""
        (staging / "demo_summary.md").write_text(summary)
        with zipfile.ZipFile(staging / "demo_evidence.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in (
                "prediction.nii.gz", "run_metadata.json", "metrics.json",
                "overlay_axial.png", "overlay_coronal.png", "overlay_sagittal.png",
                "demo_summary.md",
            ):
                archive.write(staging / name, arcname=name)
        os.replace(staging, destination)

    return DemoArtifacts(
        output_dir=destination,
        prediction_path=destination / "prediction.nii.gz",
        metadata_path=destination / "run_metadata.json",
        metrics_path=destination / "metrics.json",
        evidence_zip_path=destination / "demo_evidence.zip",
        metrics=metrics,
    )
