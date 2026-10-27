"""Display-only binary-mask surfaces in the NIfTI's physical RAS coordinates.

No mask resampling, component filtering or quantitative mesh measurements.
Marching cubes interpolates the 0.5 boundary; the original mask is authoritative.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np

MAX_INPUT_VOXELS = 128_000_000
MAX_CROP_VOXELS = 16_000_000
MAX_TRIANGLES = 250_000


def smooth_display_mesh(vertices, faces, maximum_displacement):
    """Three bounded Taubin pairs on display vertices only; preserve topology.

    Equal connectivity, no component removal. Displacement is capped in physical
    units, so even a one-voxel component cannot be erased by mesh cleanup.
    """
    from scipy.sparse import coo_matrix
    edges = np.concatenate([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    adjacency = coo_matrix((np.ones(len(edges)), (edges[:,0],edges[:,1])), shape=(len(vertices),len(vertices))).tocsr()
    adjacency.data[:] = 1
    degree = np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1)
    result = vertices.copy()
    for _ in range(3):
        for factor in (.33, -.34):
            result += factor * (adjacency @ result / degree[:,None] - result)
            delta = result - vertices
            distance = np.linalg.norm(delta, axis=1)
            result = vertices + delta * np.minimum(1, maximum_displacement/np.maximum(distance,1e-12))[:,None]
    normals = np.zeros_like(result)
    triangle = result[faces]
    cross = np.cross(triangle[:,1]-triangle[:,0], triangle[:,2]-triangle[:,0])
    for corner in range(3): np.add.at(normals, faces[:,corner], cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1,keepdims=True),1e-12)
    return result, normals


class SurfaceLimitError(ValueError):
    """The complete surface exceeds the interactive viewer's resource budget."""


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def build_surface(mask_path: Path, *, expected_sha256: str | None = None) -> dict:
    """Return a bounded, indexed surface without modifying the source NIfTI.

    Padding closes surfaces touching the image boundary, including a full mask.
    Cropping removes background only. The entire affine (including shear and
    reflection) transforms vertices; inverse transpose transforms the normals.
    """
    mask_path = mask_path.expanduser().resolve()
    digest = _digest(mask_path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('Saved mask SHA-256 differs from the recorded output; 3D view refused.')
    try:
        image = nib.load(mask_path)
    except nib.filebasedimages.ImageFileError as exc:
        raise ValueError('Could not read the NIfTI mask.') from exc
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)) or image.ndim != 3:
        raise ValueError('3D viewing requires a three-dimensional NIfTI mask.')
    if any(size < 1 for size in image.shape):
        raise ValueError('3D viewing requires a non-empty image grid.')
    if math.prod(image.shape) > MAX_INPUT_VOXELS:
        raise SurfaceLimitError('Mask grid is too large for interactive 3D. Use the slices or download the mask.')
    affine = np.asarray(image.affine, dtype=np.float64)
    linear = affine[:3, :3]
    if not np.isfinite(affine).all() or np.linalg.matrix_rank(linear) != 3:
        raise ValueError('Mask affine must be finite and invertible.')
    data = np.asanyarray(image.dataobj)
    if data.dtype.kind not in 'biuf' or not np.isfinite(data).all() or not np.isin(data, [0, 1]).all():
        raise ValueError('3D viewing requires a finite binary mask with labels 0 and 1.')
    if _digest(mask_path) != digest:
        raise ValueError('Saved mask changed while it was being read; retry the 3D view.')
    foreground = data == 1
    count = int(np.count_nonzero(foreground))
    # Preserve the declared physical unit. An unspecified unit is never called mm.
    unit = image.header.get_xyzt_units()[0]
    factor = {'meter': 1000.0, 'mm': 1.0, 'micron': 0.001}.get(unit, 1.0)
    result = {
        'schema_version': 1, 'mask_sha256': digest, 'shape': list(image.shape),
        'affine': affine.tolist(), 'coordinate_system': 'RAS',
        'spatial_unit': 'mm' if unit != 'unknown' else 'unknown',
        'source_spatial_unit': unit, 'foreground_voxels': count,
        'method': 'marching_cubes_0.5_step1', 'component_filtering': False,
        'smoothing': False, 'display_only': True,
        'positions': [], 'normals': [], 'indices': [], 'bounds': None,
        'smooth_positions': [], 'smooth_normals': [],
    }
    if not count:
        return result
    occupied = [np.flatnonzero(np.any(foreground, axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
    low = np.array([axis[0] for axis in occupied])
    high = np.array([axis[-1] + 1 for axis in occupied])
    if int(np.prod(high - low + 2)) > MAX_CROP_VOXELS:
        raise SurfaceLimitError('Complete mask extent is too large for interactive 3D. No components were removed; use the slices or mask download.')
    crop = np.pad(foreground[tuple(slice(int(a), int(b)) for a, b in zip(low, high))], 1)
    crossings = sum(np.count_nonzero(np.diff(crop, axis=axis)) for axis in range(3))
    if crossings > MAX_TRIANGLES:
        raise SurfaceLimitError('Complete mask surface is too complex for interactive 3D. Use the slices or mask download.')
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise RuntimeError('3D viewing needs scikit-image. Install pansegai[visualization] or pansegai[web] before going offline.') from exc
    vertices, faces, normals, _ = marching_cubes(crop, level=0.5, step_size=1, allow_degenerate=False)
    if len(faces) > MAX_TRIANGLES:
        raise SurfaceLimitError('Complete mask surface exceeds the triangle budget. Use the slices or mask download.')
    world = nib.affines.apply_affine(affine, vertices.astype(np.float64) + low - 1) * factor
    world_normals = normals.astype(np.float64) @ np.linalg.inv(linear)
    world_normals /= np.maximum(np.linalg.norm(world_normals, axis=1, keepdims=True), 1e-12)
    if not np.isfinite(world).all() or not np.isfinite(world_normals).all():
        raise ValueError('Mask affine produces non-finite surface coordinates.')
    # The renderer is double-sided; keep winding consistent under reflections too.
    if np.linalg.det(linear) < 0:
        faces = faces[:, ::-1]
    smooth, smooth_normals = smooth_display_mesh(world, faces, .35 * np.linalg.svd(linear, compute_uv=False).min() * factor)
    result.update(
        positions=np.round(world, 6).ravel().tolist(),
        normals=np.round(world_normals, 6).ravel().tolist(),
        indices=faces.ravel().tolist(),
        bounds=[world.min(axis=0).tolist(), world.max(axis=0).tolist()],
        smooth_positions=np.round(smooth,6).ravel().tolist(),
        smooth_normals=np.round(smooth_normals,6).ravel().tolist(),
        display_smoothing={'method':'3 bounded Taubin pairs; unchanged topology', 'maximum_displacement_in_physical_voxels':.35},
    )
    return result


def viewer_asset(name: str) -> Path:
    packaged = Path(__file__).resolve().parents[1] / 'web' / 'static'
    root = packaged if packaged.is_dir() else Path(__file__).resolve().parents[3] / 'prototype'
    return root / name


def standalone_html(surface: dict, *, title: str = 'PanSegAI · 3D prediction') -> str:
    """Self-contained local-file viewer: no server, CDN, fetch or scan required."""
    payload = json.dumps(surface, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    script = viewer_asset('surface.js').read_text(encoding='utf-8')
    controls = viewer_asset('surface-panel.html').read_text(encoding='utf-8')
    css = viewer_asset('surface.css').read_text(encoding='utf-8')
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{html.escape(title)}</title><style>'
        ':root{color-scheme:dark;--panel:#18201f;--text:#eff5f1;--muted:#b6c5be;--line:#34453d;--accent:#65ded0}'
        'body{font:16px system-ui;background:#101720;color:var(--text);max-width:1000px;margin:32px auto;padding:0 16px}'
        'button,a{font:inherit;color:inherit}button{background:#26382f;border:1px solid #647b6b;border-radius:6px;padding:8px 12px;cursor:pointer}'
        '[hidden]{display:none!important}' + css + '</style>'
        f'<h1>{html.escape(title)}</h1>' + controls +
        f'<script id="surface-data" type="application/json">{payload}</script>'
        f'<script>{script}</script></html>'
    )


def export_surface_html(mask_path: Path, output: Path) -> Path:
    if output.suffix.lower() != '.html':
        raise ValueError('3D output must have an .html extension.')
    surface = build_surface(mask_path)
    # Exclusive creation protects both source files and existing reports.
    with output.expanduser().open('x', encoding='utf-8') as stream:
        stream.write(standalone_html(surface))
    return output
