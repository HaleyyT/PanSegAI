"""Export a patient-free viewer example; no trained model or inference is run."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np

from pansegai.visualization.offline_report import export_offline_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/synthetic-review.html'))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    x, y, z = np.mgrid[-1:1:80j, -1:1:64j, -1:1:32j]
    body = (x / .85) ** 2 + (y / .7) ** 2 < 1
    reference = np.zeros(x.shape, dtype=bool)
    for centre, vertical in [(-.35, .08), (-.12, .12), (.1, .06), (.3, -.05)]:
        reference |= ((x - centre) / .2) ** 2 + ((y - vertical) / .12) ** 2 + (z / .18) ** 2 < 1
    prediction = np.roll(reference, 1, axis=0)
    scan = np.full(x.shape, -900, dtype=np.int16)
    scan[body] = 30
    scan[reference] = 95
    affine = np.diag([1.5, 1.5, 3., 1.])
    with tempfile.TemporaryDirectory(prefix='pansegai-synthetic-') as tmp:
        root = Path(tmp)
        paths = []
        for name, data in [('scan', scan), ('prediction', prediction.astype(np.uint8)), ('reference', reference.astype(np.uint8))]:
            image = nib.Nifti1Image(data, affine)
            image.header.set_xyzt_units('mm')
            path = root / (name + '.nii.gz')
            nib.save(image, path)
            paths.append(path)
        export_offline_report(paths[0], paths[1], args.out.resolve(), reference_path=paths[2], modality='CT',
                              title='Synthetic geometry demonstration — no model inference')
    print(f'Generated-data report: {args.out.resolve()}')


if __name__ == '__main__':
    main()
