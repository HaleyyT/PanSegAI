"""Render transparent, multi-slice evidence for a completed segmentation run.

This module intentionally does not run a model.  It turns a verified NIfTI
prediction and (when available) its reference label into a small static HTML
report that can be opened locally on demo day.  The report is research evidence,
not a diagnostic viewer or clinical device.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np
from scipy.ndimage import generate_binary_structure, label as connected_components

from pansegai.evaluation.generalisation import hd95_mm
from pansegai.evaluation.geometry import validate_nifti_geometry
from pansegai.evaluation.metrics import dice_score

# Keep the rendered evidence report consistent with the browser research UI.
# Prediction is solid purple; reference is dashed turquoise.  The line style is
# deliberately retained as a second distinction for viewers with colour-vision
# differences and for printed screenshots.
PREDICTION_PALETTE = ("#8a72f8", "#ff3f93", "#ffb000", "#00d4c7")
REFERENCE_COLOUR = "#19c6b3"


@dataclass(frozen=True)
class DemoViewArtifacts:
    """Static visual evidence created for one inference result."""

    output_dir: Path
    html_path: Path
    manifest_path: Path
    axial_path: Path
    coronal_path: Path
    sagittal_path: Path


def map_reference_labels(
    *, reference_path: Path, image_path: Path, target_mapping: dict[str, object], output_path: Path
) -> Path:
    """Map immutable MSD labels into the selected experiment's evaluation view.

    The raw source mask is never overwritten.  For example, the union experiment
    writes an ephemeral ``2→1`` view while the multiclass experiment writes an
    identical ``0/1/2`` view.
    """
    image = nib.load(str(image_path.expanduser().resolve()), mmap=False)
    reference = nib.load(str(reference_path.expanduser().resolve()), mmap=False)
    validate_nifti_geometry(reference, image)
    source = np.asanyarray(reference.dataobj)
    mapping = {int(source_label): int(target_label) for source_label, target_label in target_mapping.items()}
    if source.dtype.kind not in "biuf" or not np.isfinite(source).all() or not np.isin(source, list(mapping)).all():
        raise ValueError("Reference must contain finite integer labels from the target mapping (0/1/2 for MSD).")
    unknown = set(int(value) for value in np.unique(source)).difference(mapping)
    if unknown:
        raise ValueError(f"Reference contains labels absent from the target mapping: {sorted(unknown)}")
    mapped = np.zeros(source.shape, dtype=np.uint8)
    for source_label, target_label in mapping.items():
        mapped[source == source_label] = target_label
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image.__class__(mapped, image.affine.copy(), image.header.copy()), output_path)
    return output_path


def per_class_dice(prediction_path: Path, reference_path: Path, labels: set[int] | frozenset[int]) -> dict[str, object]:
    """Return transparent per-class Dice rather than hiding multiclass errors."""
    prediction = nib.load(str(prediction_path.expanduser().resolve()))
    reference = nib.load(str(reference_path.expanduser().resolve()))
    validate_nifti_geometry(prediction, reference)
    predicted = np.asanyarray(prediction.dataobj)
    expected = np.asanyarray(reference.dataobj)
    foreground = sorted(int(label) for label in labels if int(label) != 0)
    scores = {str(label): float(dice_score(predicted == label, expected == label)) for label in foreground}
    return {"per_class_dice": scores, "foreground_mean_dice": float(np.mean(list(scores.values()))) if scores else None}


def prediction_metrics(prediction_path: Path, *, minimum_component_volume_ml: float = 2.0) -> dict[str, object]:
    """Measurements derived from a predicted mask, without ground truth."""
    if not np.isfinite(minimum_component_volume_ml) or minimum_component_volume_ml <= 0:
        raise ValueError('Component diagnostic threshold must be positive and finite.')
    image = nib.load(str(prediction_path.expanduser().resolve()))
    foreground = np.asanyarray(image.dataobj) > 0
    voxels = int(np.count_nonzero(foreground))
    labelled, components = connected_components(foreground, structure=generate_binary_structure(3, 1))
    volume_mm3 = float(np.prod(image.header.get_zooms()[:3]))
    volumes = np.bincount(labelled.ravel())[1:] * volume_mm3 / 1000.0
    small = volumes < minimum_component_volume_ml
    return {
        "schema_version": 1,
        "metric_scope": "single_case_prediction_only",
        "prediction_volume_ml": voxels * volume_mm3 / 1000.0,
        "predicted_foreground_voxels": voxels,
        "predicted_component_count": int(components),
        "component_threshold_ml": minimum_component_volume_ml,
        "small_component_count": int(np.count_nonzero(small)),
        "small_component_volume_ml": float(volumes[small].sum()),
        "largest_component_volume_ml": float(volumes.max()) if len(volumes) else 0.0,
        "component_diagnostic_only": True,
    }


def live_binary_metrics(
    prediction_path: Path,
    reference_path: Path,
) -> dict[str, object]:
    """Calculate transparent, physical-space metrics for one displayed run.

    This is intentionally a *per-case evidence* helper, not an aggregate
    evaluator. It never resamples data: mismatched geometry is rejected before
    scoring. NSD is deliberately absent because evaluation v1 does not specify
    a prospective surface-distance tolerance.
    """
    prediction_image = nib.load(str(prediction_path.expanduser().resolve()))
    reference_image = nib.load(str(reference_path.expanduser().resolve()))
    validate_nifti_geometry(prediction_image, reference_image)
    prediction = np.asanyarray(prediction_image.dataobj) > 0
    reference = np.asanyarray(reference_image.dataobj) > 0
    spacing_mm = tuple(float(value) for value in prediction_image.header.get_zooms()[:3])
    voxel_volume_mm3 = float(np.prod(spacing_mm))

    true_positive = int(np.count_nonzero(prediction & reference))
    false_positive = prediction & ~reference
    false_negative = reference & ~prediction
    predicted_voxels = int(np.count_nonzero(prediction))
    reference_voxels = int(np.count_nonzero(reference))
    union_voxels = int(np.count_nonzero(prediction | reference))

    # Empty-mask behaviour follows the documented evaluation-v1 convention.
    dice = float(dice_score(prediction, reference))
    iou = 1.0 if union_voxels == 0 else float(true_positive / union_voxels)
    precision = 1.0 if predicted_voxels == 0 and reference_voxels == 0 else (
        0.0 if predicted_voxels == 0 else float(true_positive / predicted_voxels)
    )
    recall = 1.0 if predicted_voxels == 0 and reference_voxels == 0 else (
        0.0 if reference_voxels == 0 else float(true_positive / reference_voxels)
    )

    if not prediction.any() or not reference.any():
        hd95: float | None = 0.0 if not prediction.any() and not reference.any() else None
    else:
        hd95 = float(hd95_mm(prediction, reference, spacing_mm))

    structure = generate_binary_structure(rank=3, connectivity=1)

    def component_summary(mask: np.ndarray) -> tuple[int, int]:
        """Return face-connected component count and largest component voxels."""
        labelled, count = connected_components(mask, structure=structure)
        if count == 0:
            return 0, 0
        sizes = np.bincount(labelled.ravel())[1:]
        return int(count), int(sizes.max())

    prediction_components, _ = component_summary(prediction)
    _, largest_fp_voxels = component_summary(false_positive)
    _, largest_fn_voxels = component_summary(false_negative)
    reference_volume_ml = reference_voxels * voxel_volume_mm3 / 1000.0
    prediction_volume_ml = predicted_voxels * voxel_volume_mm3 / 1000.0

    return {
        "schema_version": 1,
        "metric_scope": "single_case_binary_foreground",
        "spacing_mm": list(spacing_mm),
        "dice": dice,
        "hd95_mm": hd95,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "nsd": None,
        "nsd_status": "NOT_CONFIGURED_EVALUATION_V1_NO_PROSPECTIVE_TOLERANCE",
        "reference_volume_ml": reference_volume_ml,
        "prediction_volume_ml": prediction_volume_ml,
        "absolute_volume_error_ml": abs(prediction_volume_ml - reference_volume_ml),
        "relative_volume_error_pct": None if reference_volume_ml == 0 else 100.0 * (prediction_volume_ml - reference_volume_ml) / reference_volume_ml,
        "predicted_component_count": prediction_components,
        "predicted_foreground_voxels": predicted_voxels,
        "false_positive_volume_ml": float(np.count_nonzero(false_positive) * voxel_volume_mm3 / 1000.0),
        "false_negative_volume_ml": float(np.count_nonzero(false_negative) * voxel_volume_mm3 / 1000.0),
        "symmetric_difference_volume_ml": float(np.count_nonzero(prediction ^ reference) * voxel_volume_mm3 / 1000.0),
        "largest_false_positive_component_ml": largest_fp_voxels * voxel_volume_mm3 / 1000.0,
        "largest_false_negative_component_ml": largest_fn_voxels * voxel_volume_mm3 / 1000.0,
    }


def _take(data: np.ndarray, axis: int, index: int) -> np.ndarray:
    """Return an orientated 2-D plane for display."""
    return np.take(data, index, axis=axis).T


def _display_limits(data: np.ndarray) -> tuple[float, float]:
    values = np.asarray(data)[np.isfinite(data)]
    if values.size == 0:
        return 0.0, 1.0
    lower, upper = np.percentile(values, (1.0, 99.0))
    return float(lower), float(upper if upper > lower else lower + 1.0)


def _foreground_slices(reference: np.ndarray | None, prediction: np.ndarray) -> dict[str, list[int]]:
    """Select views from reference first, otherwise from prediction.

    This selection looks only at anatomy extent, never Dice or another model
    outcome.  Five axial views prevent a single attractive slice from standing
    in for the 3-D volume.
    """
    support = np.argwhere((reference if reference is not None else prediction) > 0)
    if support.size == 0:
        centre = [size // 2 for size in prediction.shape]
        return {"axial": [centre[2]] * 5, "coronal": [centre[1]], "sagittal": [centre[0]]}
    lower, upper = support.min(axis=0), support.max(axis=0)
    axial = [int(round(lower[2] + fraction * (upper[2] - lower[2]))) for fraction in (0.1, 0.3, 0.5, 0.7, 0.9)]
    centre = np.rint(np.median(support, axis=0)).astype(int)
    return {"axial": axial, "coronal": [int(centre[1])], "sagittal": [int(centre[0])]}


def _labels(mask: np.ndarray) -> list[int]:
    return [int(label) for label in np.unique(mask) if int(label) != 0]


def _draw_slice(
    axis: plt.Axes,
    image: np.ndarray,
    prediction: np.ndarray,
    reference: np.ndarray | None,
    *,
    plane_axis: int,
    index: int,
    limits: tuple[float, float],
    colours: dict[int, str],
) -> None:
    axis.imshow(_take(image, plane_axis, index), cmap="gray", origin="lower", vmin=limits[0], vmax=limits[1])
    predicted_slice = _take(prediction, plane_axis, index)
    for label in _labels(prediction):
        if np.any(predicted_slice == label):
            axis.contour(predicted_slice == label, levels=[0.5], colors=[colours[label]], linewidths=1.4, zorder=3)
    if reference is not None:
        reference_slice = _take(reference, plane_axis, index)
        for label in _labels(reference):
            if np.any(reference_slice == label):
                axis.contour(
                    reference_slice == label,
                    levels=[0.5],
                    colors=[REFERENCE_COLOUR],
                    linestyles=["--"],
                    linewidths=1.1,
                    zorder=2,
                )
    axis.set_title(f"slice {index}")
    axis.axis("off")


def render_demo_views(
    *,
    image_path: Path,
    prediction_path: Path,
    output_dir: Path,
    title: str,
    target_name: str,
    label_names: dict[int, str],
    reference_path: Path | None = None,
    run_metadata_path: Path | None = None,
    offline_navigation: bool = False,
) -> DemoViewArtifacts:
    """Create axial, coronal and sagittal overlays plus a no-server HTML page."""
    destination = output_dir.expanduser().resolve()
    if destination.exists():
        raise ValueError(f"Demo view directory already exists: {destination}")
    destination.mkdir(parents=True)
    try:
        image = nib.load(str(image_path.expanduser().resolve()))
        prediction = nib.load(str(prediction_path.expanduser().resolve()))
        validate_nifti_geometry(prediction, image)
        image_data = np.asanyarray(image.dataobj)
        prediction_data = np.asanyarray(prediction.dataobj).astype(np.uint8)
        reference_data: np.ndarray | None = None
        if reference_path is not None:
            reference = nib.load(str(reference_path.expanduser().resolve()))
            validate_nifti_geometry(reference, image)
            reference_data = np.asanyarray(reference.dataobj).astype(np.uint8)
    except Exception:
        # Do not leave a partial report that could be mistaken for evidence.
        for item in destination.iterdir():
            item.unlink()
        destination.rmdir()
        raise

    all_labels = set(_labels(prediction_data)) | (set(_labels(reference_data)) if reference_data is not None else set())
    unknown = sorted(all_labels.difference(label_names))
    if unknown:
        raise ValueError(f"Label names are missing for prediction/reference labels: {unknown}")
    colours = {
        label: PREDICTION_PALETTE[index % len(PREDICTION_PALETTE)]
        for index, label in enumerate(sorted(all_labels))
    }
    selected = _foreground_slices(reference_data, prediction_data)
    limits = _display_limits(image_data)

    legend = [Line2D([0], [0], color=colours[label], label=f"Prediction: {label_names[label]}") for label in sorted(all_labels)]
    if reference_data is not None:
        legend.append(Line2D([0], [0], color=REFERENCE_COLOUR, linestyle="--", label="Reference"))

    figure, axes = plt.subplots(1, 5, figsize=(19, 4.5))
    for panel, index in zip(axes, selected["axial"], strict=True):
        _draw_slice(panel, image_data, prediction_data, reference_data, plane_axis=2, index=index, limits=limits, colours=colours)
    figure.suptitle(title)
    if legend:
        figure.legend(handles=legend, loc="lower center", ncol=min(4, len(legend)))
    figure.tight_layout(rect=(0, 0.08, 1, 0.94))
    axial = destination / "overlay_axial.png"
    figure.savefig(axial, dpi=160, bbox_inches="tight")
    plt.close(figure)

    paths: dict[str, Path] = {"axial": axial}
    for name, plane_axis in (("coronal", 1), ("sagittal", 0)):
        figure, panel = plt.subplots(figsize=(7, 6))
        _draw_slice(panel, image_data, prediction_data, reference_data, plane_axis=plane_axis, index=selected[name][0], limits=limits, colours=colours)
        figure.suptitle(title)
        if legend:
            figure.legend(handles=legend, loc="lower center", ncol=min(4, len(legend)))
        figure.tight_layout(rect=(0, 0.08, 1, 0.94))
        paths[name] = destination / f"overlay_{name}.png"
        figure.savefig(paths[name], dpi=160, bbox_inches="tight")
        plt.close(figure)

    metadata: dict[str, object] = {}
    if run_metadata_path is not None and run_metadata_path.is_file():
        metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
    from pansegai.visualization.surface import render_surface, SurfaceLimitError
    try:
        surface = render_surface(prediction_path, destination / 'surface3d', title=title)
        surface_link = "<p><a style='color:#b8a8ff' href='surface3d/index.html'>Open interactive 3D surface</a></p>"
    except (SurfaceLimitError, RuntimeError) as exc:
        # A graphics/resource limit must not discard valid slices or inference.
        surface = {'status': 'UNAVAILABLE', 'reason': str(exc)}
        surface_link = '<p>3D view unavailable: ' + html.escape(str(exc)) + '. Use the slice overlays.</p>'
    manifest = {
        "schema_version": 1,
        "title": title,
        "target_name": target_name,
        "target_labels": {str(label): label_names[label] for label in sorted(all_labels)},
        "reference_present": reference_data is not None,
        "selected_slices": selected,
        "images": {name: path.name for name, path in paths.items()},
        "run_metadata": metadata,
        "surface3d": surface,
        "render_style": {
            "prediction": "solid purple contour",
            "reference": "dashed turquoise contour",
        },
        "warning": "Research demonstration only. Not locked-test, external-validation or clinical evidence.",
    }
    manifest_path = destination / "demo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    html_path = destination / "index.html"
    escaped_title = html.escape(title)
    html_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>PanSegAI demo</title>"
        "<style>body{font:16px system-ui;margin:32px auto;max-width:1200px;background:#101720;color:#ecf4f3}"
        "img{width:100%;margin:16px 0;border:1px solid #466}small{color:#b7c8c6}</style>"
        f"<h1>{escaped_title}</h1><p>{html.escape(target_name)}</p>"
        "<small>Solid purple contour: prediction. Dashed turquoise contour: reference, if provided. "
        "Research demonstration only; not clinical evidence.</small>"
        f"{surface_link}"
        "<h2>Five axial views</h2><img src='overlay_axial.png'><h2>Coronal view</h2>"
        "<img src='overlay_coronal.png'><h2>Sagittal view</h2><img src='overlay_sagittal.png'>",
        encoding="utf-8",
    )
    if offline_navigation:
        from pansegai.visualization.offline_report import export_offline_report
        combined = destination / 'offline-review.html'
        try:
            export_offline_report(image_path, prediction_path, combined,
                                  reference_path=reference_path, metadata_path=run_metadata_path,
                                  modality=str(metadata.get('modality', 'CT')), title=title)
        except (OSError, ValueError, RuntimeError):
            html_path.unlink(missing_ok=True)
            raise
        # Retain the previous static report and its five-slice montage/PNG files.
        # The main index is the portable combined report; both views are available.
        html_path.replace(destination / 'static-overlays.html')
        combined.replace(html_path)
    return DemoViewArtifacts(destination, html_path, manifest_path, paths["axial"], paths["coronal"], paths["sagittal"])
