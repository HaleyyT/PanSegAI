"""Binary case-level MRI metrics; distances use each volume's physical affine."""
import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure, label
from scipy.spatial import cKDTree


def binary_metrics(prediction, reference, prediction_affine, reference_affine):
    p, r = np.asarray(prediction), np.asarray(reference)
    if p.shape != r.shape or p.ndim != 3:
        raise ValueError("Prediction/reference must be paired 3D arrays")
    if any(not np.isfinite(a).all() or not set(np.unique(a)).issubset({0, 1}) for a in (p, r)):
        raise ValueError("Expected finite binary labels only")
    affines = [np.asarray(a) for a in (prediction_affine, reference_affine)]
    if any(a.shape != (4, 4) or not np.isfinite(a).all() or abs(np.linalg.det(a[:3, :3])) < 1e-12 for a in affines):
        raise ValueError("Invalid physical affine")
    p, r = p.astype(bool), r.astype(bool)
    np_, nr = int(p.sum()), int(r.sum())
    intersection = int((p & r).sum())
    union = int((p | r).sum())
    pv, rv = [abs(float(np.linalg.det(a[:3, :3]))) / 1000 for a in affines]
    hd95 = None
    if np_ and nr:
        structure = generate_binary_structure(3, 1)
        points = []
        for mask, affine in zip((p, r), affines):
            indices = np.argwhere(mask ^ binary_erosion(mask, structure=structure, border_value=0))
            points.append(indices @ affine[:3, :3].T + affine[:3, 3])
        distances = np.concatenate([cKDTree(points[1]).query(points[0])[0], cKDTree(points[0]).query(points[1])[0]])
        hd95 = float(np.percentile(distances, 95))
    return {
        "dice": 2 * intersection / (np_ + nr) if np_ + nr else 1.0,
        "iou": intersection / union if union else 1.0,
        "precision": intersection / np_ if np_ else None,
        "recall": intersection / nr if nr else None,
        "hd95_mm": hd95,
        "predicted_volume_ml": np_ * pv, "reference_volume_ml": nr * rv,
        "signed_volume_error_ml": np_ * pv - nr * rv,
        "false_positive_ml": int((p & ~r).sum()) * pv,
        "false_negative_ml": int((r & ~p).sum()) * rv,
        "predicted_components": int(label(p)[1]),
        "segmentation_state": "NONEMPTY" if np_ and nr else ("EMPTY_PREDICTION" if nr else "EMPTY_REFERENCE"),
    }
