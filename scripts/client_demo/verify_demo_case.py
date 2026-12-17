"""Verify a saved AHN_0002 demo mask against the sealed Mac rehearsal record."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import nibabel as nib


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',type=Path,required=True);p.add_argument('--prediction',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.release.resolve();expected=json.loads((root/'demo_materials/EXPECTED_MRI_CASE.json').read_text())
    if a.output.exists():p.error('Choose a new output path; earlier results are preserved.')
    mask=nib.load(a.prediction);image=nib.load(root/'demo_mri_replay/scan.nii.gz');reference=nib.load(root/'demo_mri_replay/reference.nii.gz')
    values=np.asanyarray(mask.dataobj)
    if not np.isfinite(values).all() or not np.isin(values,[0,1]).all():p.error('Prediction must be a finite binary0/1 mask.')
    pred=values.astype(np.uint8);ref=np.asanyarray(reference.dataobj)>0;foreground=pred>0
    tp=int((foreground&ref).sum());fp=int((foreground&~ref).sum());fn=int((~foreground&ref).sum());dice=2*tp/(2*tp+fp+fn)
    digest=hashlib.sha256(pred.tobytes()).hexdigest()
    checks={'original_shape':list(mask.shape)==expected['shape']==list(image.shape),
            'prediction_affine_exact_input':bool(np.array_equal(mask.affine,image.affine)),
            'reference_grid_within_original_tolerance':bool(np.allclose(mask.affine,reference.affine,rtol=0,atol=1e-5)),
            'input_bytes':hashlib.file_digest((root/'demo_mri_replay/scan.nii.gz').open('rb'),'sha256').hexdigest()==expected['input_sha256'],
            'reference_bytes':hashlib.file_digest((root/'demo_mri_replay/reference.nii.gz').open('rb'),'sha256').hexdigest()==expected['reference_sha256'],
            'same_mask_voxels_as_recorded_rehearsal':digest==expected['prediction_array_sha256'],
            'same_score_and_counts':all(x==expected[k] for k,x in [('tp',tp),('fp',fp),('fn',fn),('dice',dice)])}
    result={'status':'PASS' if all(checks.values()) else 'DIFFERENCE_REQUIRES_REVIEW','case':'AHN_0002','checks':checks,'dice':dice,'tp':tp,'fp':fp,'fn':fn,'foreground_voxels':int(foreground.sum()),'note':'Saved-case identity and reproducibility check; not an accuracy guarantee or cohort result. Retain differences and investigate; never edit the mask to match.'}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));return 0 if all(checks.values()) else 2


if __name__=='__main__':raise SystemExit(main())
