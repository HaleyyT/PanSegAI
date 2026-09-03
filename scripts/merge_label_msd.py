import nibabel as nib
import numpy as np
import glob
import os

input_dir = 'tomergeTr'
output_dir = 'labelsTr_merged'
os.makedirs(output_dir, exist_ok=True)

for path in glob.glob(os.path.join(input_dir, '*.nii')):
    img = nib.load(path)
    label = img.get_fdata().astype(np.uint8)

    merged = np.where(label > 0, 1, 0).astype(np.uint8)

    merged_img = nib.Nifti1Image(merged, affine=img.affine, header=img.header)
    merged_img.header.set_data_dtype(np.uint8)

    out_path = os.path.join(output_dir, os.path.basename(path))
    nib.save(merged_img, out_path)
    print(f"Saved {out_path}")