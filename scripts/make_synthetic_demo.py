"""Generate geometric CT-like fixtures without source scans or model weights."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def main():
    output = Path(__file__).resolve().parents[1] / "prototype" / "assets"
    output.mkdir(parents=True, exist_ok=True)

    grid = np.mgrid[-1:1:64j, -1:1:64j, -1:1:40j]
    x, y, z = grid
    body = (x / 0.88) ** 2 + (y / 0.74) ** 2 + (z / 1.2) ** 2 < 1
    mask = ((x - 0.08) / 0.48) ** 2 + ((y + 0.07 + 0.24 * x) / 0.14) ** 2 + (z / 0.29) ** 2 < 1
    core = (x / 0.6) ** 2 + (y / 0.48) ** 2 + (z / 0.85) ** 2 < 1
    signal = np.where(body, -90 + 25 * np.cos(9 * x) * np.cos(7 * y), -1000)
    signal = np.where(core, 42 + 18 * np.cos(11 * x + 3 * y), signal)
    signal = np.where(mask, 95, signal)
    affine = np.diag([2.0, 2.0, 3.0, 1.0])

    nib.save(nib.Nifti1Image(signal.astype(np.int16), affine), output / "ct_scan.nii.gz")
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), output / "pancreas_mask.nii.gz")

    middle = signal.shape[2] // 2
    intensity = np.clip((signal[:, :, middle].T + 160) / 340, 0, 1)
    gray = np.repeat(intensity[..., None], 3, axis=-1)
    overlay = gray.copy()
    selected = mask[:, :, middle].T
    overlay[selected] = 0.45 * gray[selected] + 0.55 * np.array([0.16, 0.83, 0.70])
    plt.imsave(output / "synthetic_slice.png", gray, origin="lower")
    plt.imsave(output / "synthetic_slice_overlay.png", overlay, origin="lower")


if __name__ == "__main__":
    main()
