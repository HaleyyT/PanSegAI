"""Export geometry-checked axial slices for the browser, without report furniture."""
from pathlib import Path
import json

import nibabel as nib
import numpy as np
from PIL import Image
from pansegai.evaluation.geometry import validate_nifti_geometry


def export_slice_stack(image_path: Path, prediction_path: Path,
                       reference_path: Path | None, output_dir: Path, *, modality: str = "CT") -> dict:
    if modality not in {'CT', 'MRI_T2'}:
        raise ValueError('Unsupported viewer modality.')
    image = nib.load(str(image_path))
    prediction = nib.load(str(prediction_path))
    validate_nifti_geometry(prediction, image)
    reference = nib.load(str(reference_path)) if reference_path else None
    if reference is not None:
        validate_nifti_geometry(reference, image)
    # Apply the same canonical orientation to all three volumes. Axial display:
    # patient's right at screen left, anterior at screen top.
    image = nib.as_closest_canonical(image)
    prediction = nib.as_closest_canonical(prediction)
    reference = nib.as_closest_canonical(reference) if reference is not None else None
    if len(image.shape) != 3:
        raise ValueError('Slice viewer requires a 3D volume.')
    ct = np.asarray(image.dataobj, dtype=np.float32)
    pred = np.asarray(prediction.dataobj) > 0
    ref = np.asarray(reference.dataobj) > 0 if reference is not None else None
    destination = output_dir / 'slices'
    destination.mkdir()
    area = pred.sum(axis=(0, 1)).tolist()
    ref_area = ref.sum(axis=(0, 1)).tolist() if ref is not None else None
    spacing = [float(x) for x in image.header.get_zooms()[:3]]
    if modality == 'MRI_T2':
        values = ct[np.isfinite(ct) & (ct != 0)]
        low, high = np.percentile(values, [1, 99]) if values.size else (0.0, 1.0)
        high = max(float(high), float(low) + 1.0)
    else:
        low, high = -160.0, 240.0
    for index in range(ct.shape[2]):
        # Fixed abdominal CT window: level 40 HU, width 400 HU.
        pixels = np.nan_to_num(ct[:, :, index], nan=-160, posinf=240, neginf=-160)
        gray = (np.clip((pixels - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(np.rot90(gray)).save(destination / f'{index:04d}_ct.png')
        for name, mask, colour in [('prediction', pred, (155, 114, 255)),
                                   ('reference', ref, (39, 201, 184))]:
            if mask is None:
                continue
            selected = np.rot90(mask[:, :, index])
            rgba = np.zeros((*selected.shape, 4), dtype=np.uint8)
            rgba[selected, :3] = colour
            rgba[selected, 3] = 255
            Image.fromarray(rgba).save(destination / f'{index:04d}_{name}.png')
    foreground = np.array(area) + (np.array(ref_area) if ref_area is not None else 0)
    manifest = {'count': ct.shape[2], 'initial_index': int(np.argmax(foreground)) if foreground.any() else ct.shape[2] // 2,
                'shape': list(ct.shape), 'spacing_mm': spacing,
                'display_aspect': ct.shape[0] * spacing[0] / (ct.shape[1] * spacing[1]),
                'prediction_voxels_by_slice': area, 'reference_voxels_by_slice': ref_area,
                'reference_present': ref is not None, 'orientation': 'RAS',
                'modality': modality, 'window_level': float((low+high)/2), 'window_width': float(high-low),
                'display_normalization': 'MRI nonzero-volume 1st–99th percentile' if modality == 'MRI_T2' else 'CT fixed HU window'}
    (output_dir / 'slice_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return manifest
