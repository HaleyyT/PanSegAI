"""Illustrative development-only multi-slice review; not clinical adjudication."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from audit_ct_development_evidence import BASE, MANIFEST, OUT, RAW, sha


def main():
    records = {r['case_id']: r for r in csv.DictReader(MANIFEST.open()) if r['role'] == 'development'}
    audited = {r['case_id']: r for r in csv.DictReader((OUT / 'development_case_audit.csv').open())}
    historical = {r['case_id']: r for r in csv.DictReader((BASE / 'three_fold_analysis/all_oof_cases.csv').open())}
    cases = ['pancreas_402', 'pancreas_126', 'pancreas_415', 'pancreas_043']
    destination = OUT / 'illustrative_development_slices.png'
    if destination.exists():
        raise FileExistsError(destination)
    figure, axes = plt.subplots(len(cases), 4, figsize=(16, 16), facecolor='#111827')
    for row, case in enumerate(cases):
        assert case in records
        image_path = RAW / f'imagesTr/{case}.nii.gz'
        assert sha(image_path) == records[case]['image_sha256']
        image = np.asarray(nib.as_closest_canonical(nib.load(str(image_path))).dataobj)
        ref = np.asarray(nib.as_closest_canonical(nib.load(str(RAW / f'labelsTr/{case}.nii.gz'))).dataobj) > 0
        fold = int(records[case]['cv_fold'])
        pred = np.asarray(nib.as_closest_canonical(nib.load(str(BASE / f'fold{fold}' / historical[case]['prediction_relative_path']))).dataobj) == 1
        occupied = np.where(ref.any(axis=(0, 1)))[0]
        slices = [int(np.quantile(occupied, q)) for q in [.15, .5, .85]]
        slices.append(int(np.argmax((pred & ~ref).sum(axis=(0, 1)))))
        for col, z in enumerate(slices):
            ax = axes[row, col]
            ax.imshow(image[:, :, z].T, cmap='gray', vmin=-160, vmax=240, origin='lower')
            overlay = np.zeros((*pred[:, :, z].T.shape, 4))
            overlay[pred[:, :, z].T] = [.55, .40, 1., .4]
            ax.imshow(overlay, origin='lower')
            if ref[:, :, z].any():
                ax.contour(ref[:, :, z].T, levels=[.5], colors=['#14b8a6'], linewidths=1)
            ax.set_title(f'{case} | z={z} | ' + ('maximum FP slice' if col == 3 else 'reference extent'), color='white', fontsize=10)
            ax.axis('off')
        print(f'Illustrative slices: {case}; Dice={audited[case]["nnunet_dice"]}', flush=True)
    figure.suptitle('Development-only review: purple prediction fill; teal union-reference contour\nThree reference-extent slices and one maximum-FP slice per case; not a radiological diagnosis', color='white', fontsize=14)
    figure.tight_layout(rect=[0, 0, 1, .95])
    figure.savefig(destination, dpi=120, facecolor=figure.get_facecolor())
    plt.close(figure)


if __name__ == '__main__':
    main()
