"""Headless slice extraction and rendering for scan/mask review.

Companion to `pansegai infer`: given an existing scan and, optionally, an
existing 0/1 mask on the same grid (typically produced by `infer`), render
one 2D slice as scan-only, mask-only, or a scan+mask overlay.

Voxel array order follows the NIfTI file directly (`data[i, j, k]`); this
does not correct orientation against patient left/right, anterior/posterior
or superior/inferior. Research and review use only, not a clinical tool.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import nibabel as nib
import numpy as np

from pansegai.evaluation.geometry import validate_nifti_geometry
from pansegai.inference.backends import NiftiImage
from pansegai.inference.io import load_ct_image


AXES = ("axial", "coronal", "sagittal")
MODES = ("scan", "mask", "overlay")


def load_scan(path: Path) -> tuple[NiftiImage, np.ndarray]:
    """Load and validate a scan, returning the image and its voxel array."""
    image = load_ct_image(path)
    data = np.asanyarray(image.dataobj, dtype=np.float32)
    return image, data


def load_mask(path: Path, *, reference: NiftiImage) -> np.ndarray:
    """Load a binary 0/1 mask that occupies the same grid as `reference`."""
    path = path.expanduser().resolve()

    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("Mask must be a .nii or .nii.gz file.")

    if not path.is_file():
        raise ValueError(f"Mask file does not exist or is not a file: {path}")

    try:
        image = nib.load(path)

    except Exception as exc:
        raise ValueError(f"Could not read mask: {path}: {exc}") from exc

    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError("Mask must be a NIfTI image.")

    validate_nifti_geometry(image, reference)

    data = np.asanyarray(image.dataobj)

    if not np.isfinite(data).all():
        raise ValueError("Mask voxels contain NaN or infinite values.")

    labels = np.unique(data)

    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Mask must be binary with labels 0 and 1; got {labels[:10].tolist()}.")

    return data.astype(np.float32)


def slice_count(shape: tuple[int, int, int], axis: str) -> int:
    """Number of slices available along `axis` for a volume of `shape`."""
    nx, ny, nz = shape
    return {"axial": nz, "coronal": ny, "sagittal": nx}[axis]


def middle_slice(shape: tuple[int, int, int], axis: str) -> int:
    """The centre slice index along `axis`."""
    return (slice_count(shape, axis) - 1) // 2


def extract_slice(data: np.ndarray, axis: str, index: int) -> np.ndarray:
    """Return one 2D plane from a 3D volume, transposed for display."""
    count = slice_count(data.shape, axis)

    if not (0 <= index < count):
        raise ValueError(f"Slice {index} is out of range for axis '{axis}' (0-{count - 1}).")

    if axis == "axial":
        plane = data[:, :, index]

    elif axis == "coronal":
        plane = data[:, index, :]

    else:
        plane = data[index, :, :]

    return plane.T  # same convention for every axis, so scan/mask stay aligned


def _to_grayscale_rgb(plane: np.ndarray) -> np.ndarray:
    minimum = float(plane.min())
    maximum = float(plane.max())
    span = (maximum - minimum) or 1.0
    scaled = np.clip(((plane - minimum) / span) * 255.0, 0, 255).astype(np.uint8)
    return np.stack([scaled, scaled, scaled], axis=-1)


def _to_mask_rgb(plane: np.ndarray) -> np.ndarray:
    on = (plane > 0.5).astype(np.uint8) * 255
    return np.stack([on, on, on], axis=-1)


def _apply_overlay(rgb: np.ndarray, mask_plane: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    on = mask_plane > 0.5
    blended = rgb.astype(np.float32)
    blended[on, 0] = blended[on, 0] * (1 - alpha) + 255 * alpha
    blended[on, 1] = blended[on, 1] * (1 - alpha)
    blended[on, 2] = blended[on, 2] * (1 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def render_slice(scan_plane: np.ndarray | None, mask_plane: np.ndarray | None, *, mode: str) -> np.ndarray:
    """Render one already-extracted slice pair as an (H, W, 3) uint8 image."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'; choose from {MODES}.")

    if mode == "mask":
        if mask_plane is None:
            raise ValueError("'mask' mode requires a mask.")
        return _to_mask_rgb(mask_plane)

    if scan_plane is None:
        raise ValueError(f"'{mode}' mode requires a scan.")

    rgb = _to_grayscale_rgb(scan_plane)

    if mode == "overlay":
        if mask_plane is None:
            raise ValueError("'overlay' mode requires a mask.")
        rgb = _apply_overlay(rgb, mask_plane)

    return rgb


def save_slice(rgb: np.ndarray, output: Path) -> None:
    """Save an (H, W, 3) uint8 image as a PNG, with no display required."""
    output.parent.mkdir(parents=True, exist_ok=True)
    mpimg.imsave(output, rgb)
