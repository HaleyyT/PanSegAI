#!/usr/bin/env python3
"""Render traceable multi-slice MRI screening evidence without editing sources.

Each row shows five axial slices spanning the source foreground plus coronal
and sagittal views. Display-only crops include 25 mm context and use physical
pixel aspect. Canonical orientation is a display transform, not preprocessing.
"""
import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def render_focused(case, image, mask, spacing, audit, destination, evidence):
    """Inspect every foreground axial slice, not just a representative sample."""
    foreground = np.argwhere(mask)
    low, high = foreground.min(axis=0), foreground.max(axis=0)
    margin = np.ceil(25 / spacing).astype(int)
    start = np.maximum(0, low - margin)
    end = np.minimum(image.shape, high + margin + 1)
    indices = list(range(max(0, int(low[2]) - 1), min(image.shape[2], int(high[2]) + 2)))
    fig, axes = plt.subplots((len(indices) + 4) // 5, 5, figsize=(15, 3 * ((len(indices) + 4) // 5)), squeeze=False)
    lo, hi = np.percentile(image[image != 0], (1, 99))
    for panel in axes.flat:
        panel.axis('off')
    for panel, index in zip(axes.flat, indices):
        bounds = (slice(start[0], end[0]), slice(start[1], end[1]), index)
        plane, label = image[bounds].T, mask[bounds].T
        panel.imshow(plane, cmap='gray', origin='lower', vmin=lo, vmax=hi, aspect=spacing[1] / spacing[0])
        if label.any() and not label.all():
            panel.contour(label, levels=[0.5], colors=['#ff5c33'], linewidths=0.8, origin='lower')
        panel.set_title(f'RAS axial {index}: {int(label.sum())} foreground voxels', fontsize=9)
    fig.suptitle(f'{case}: every foreground axial slice plus adjacent context; source mask, no cleaning')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(destination, dpi=100)
    plt.close(fig)
    evidence.append({'case_id': case, 'sheet': str(destination.relative_to(ROOT)),
                     'display_orientation': 'RAS', 'axial_indices': indices,
                     'all_foreground_axial_slices': True, 'display_only': True,
                     'source_image_sha256': audit['image_sha256'],
                     'source_mask_sha256': audit['mask_sha256']})


def render_batch(cases, destination, evidence):
    fig, axes = plt.subplots(len(cases), 7, figsize=(21, 3.5 * len(cases)), squeeze=False)
    for row_index, (case, image, mask, spacing, audit) in enumerate(cases):
        foreground = np.argwhere(mask)
        low, high = foreground.min(axis=0), foreground.max(axis=0)
        margin = np.ceil(25 / spacing).astype(int)
        start = np.maximum(0, low - margin)
        end = np.minimum(image.shape, high + margin + 1)
        bounds = tuple(slice(int(a), int(b)) for a, b in zip(start, end))
        cropped, cmask = image[bounds], mask[bounds]
        lo, hi = np.percentile(image[image != 0], (1, 99))
        axial = np.linspace(low[2], high[2], 5).round().astype(int).tolist()
        planes = [(2, k) for k in axial]
        for axis in (1, 0):
            remaining = tuple(i for i in range(3) if i != axis)
            planes.append((axis, int(np.argmax(mask.sum(axis=remaining)))))
        for panel, (axis, index) in zip(axes[row_index], planes):
            plane = np.take(cropped, index - start[axis], axis=axis).T
            label = np.take(cmask, index - start[axis], axis=axis).T
            remaining = [i for i in range(3) if i != axis]
            aspect = spacing[remaining[1]] / spacing[remaining[0]]
            panel.imshow(plane, cmap='gray', origin='lower', vmin=lo, vmax=hi, aspect=aspect)
            if label.any() and not label.all():
                panel.contour(label, levels=[0.5], colors=['#ff5c33'], linewidths=0.8, origin='lower')
            panel.set_title(f'{case}: {"SCA"[axis]} {index}', fontsize=10)
            panel.axis('off')
        axes[row_index, 0].set_ylabel(case)
        evidence.append({
            'case_id': case, 'sheet': str(destination.relative_to(ROOT)),
            'display_orientation': 'RAS', 'axial_indices': axial,
            'foreground_bbox_min_ras': low.tolist(), 'foreground_bbox_max_ras': high.tolist(),
            'source_image_sha256': audit['image_sha256'], 'source_mask_sha256': audit['mask_sha256'],
            'display_only': True, 'context_margin_mm': 25,
        })
    fig.suptitle('Source-mask QC: five foreground-spanning axial slices + coronal/sagittal; no model predictions', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(destination, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--focused', action='store_true', help='Every foreground slice of masks with largest component fraction below 0.95.')
    parser.add_argument('--case-ids', nargs='+', help='Explicit additional cases requiring focused evidence.')
    parser.add_argument('--inventory-gaps', action='store_true', help='Check source hashes and internal empty mask slices across the entire audit cohort.')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        raise ValueError('Use a new evidence directory; never overwrite a review.')
    args.output.mkdir(parents=True)
    audit_dir = ROOT / 'reports/data_audit/pansegdata_t2'
    audit = {r['case_id']: r for r in csv.DictReader((audit_dir / 'case_audit_v1.csv').open())}
    selection = list(csv.DictReader((audit_dir / 'human_qc_selection_v1.csv').open()))
    if args.focused:
        selection = [r for r in selection if float(audit[r['case_id']]['largest_component_fraction']) < 0.95]
    if args.case_ids:
        if set(args.case_ids) - set(audit):
            raise ValueError('Unknown requested case IDs')
        selection = [{'case_id': case} for case in sorted(set(args.case_ids))]
    if args.inventory_gaps:
        selection = [{'case_id': case} for case in sorted(audit)]
    evidence, batch = [], []
    with zipfile.ZipFile(ROOT / 'data/raw/panSegData/Pancreas_MRI_Dataset/t2.zip') as archive:
        with tempfile.TemporaryDirectory(prefix='mri_qc_display_') as temporary:
            for number, selected in enumerate(selection, 1):
                case = selected['case_id']
                row = audit[case]
                volumes = []
                for kind in ('image', 'mask'):
                    data = archive.read(row[f'{kind}_archive_member'])
                    if hashlib.sha256(data).hexdigest() != row[f'{kind}_sha256']:
                        raise ValueError(f'Changed source: {case} {kind}')
                    path = Path(temporary) / f'{kind}.nii.gz'
                    path.write_bytes(data)
                    volumes.append(nib.as_closest_canonical(nib.load(path)))
                image = np.asanyarray(volumes[0].dataobj)
                mask = np.asanyarray(volumes[1].dataobj) > 0
                spacing = np.asarray(volumes[0].header.get_zooms()[:3])
                if args.inventory_gaps:
                    counts = mask.sum(axis=(0, 1))
                    foreground_indices = np.flatnonzero(counts)
                    if not len(foreground_indices):
                        raise ValueError(f'Empty source foreground: {case}')
                    gaps = [int(k) for k in range(int(foreground_indices[0]), int(foreground_indices[-1]) + 1) if counts[k] == 0]
                    evidence.append({'case_id': case, 'internal_empty_axial_indices_ras': gaps,
                                     'source_image_sha256': row['image_sha256'], 'source_mask_sha256': row['mask_sha256']})
                    if number % 50 == 0 or number == len(selection):
                        print(f'Checked source and slice gaps {number}/{len(selection)}', flush=True)
                    continue
                if args.focused or args.case_ids:
                    render_focused(case, image, mask, spacing, row, args.output / f'focused_{case}.png', evidence)
                    print(f'Rendered focused {number}/{len(selection)}', flush=True)
                    continue
                batch.append((case, image, mask, spacing, row))
                if len(batch) == 4 or number == len(selection):
                    destination = args.output / f'sheet_{(number - 1) // 4 + 1:02d}.png'
                    render_batch(batch, destination, evidence)
                    print(f'Rendered {number}/{len(selection)}', flush=True)
                    batch = []
    record = {'case_count': len(evidence), 'review_basis': 'DISPLAY_SCREENING_NOT_FULL_VOLUME_RADIOLOGIST_REVIEW',
              'cases': evidence, 'raw_data_modified': False,
              'sheet_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob('*.png')}}
    (args.output / 'atlas_provenance.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
