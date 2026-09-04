import os
import glob
import nibabel as nib
import numpy as np
from scipy import ndimage

input_dir = 'labelsTr'
results = []

files = glob.glob(os.path.join(input_dir, '*.nii'))
print(f"Found {len(files)} label files")

for path in files:
    img = nib.load(path)
    label = img.get_fdata().astype(np.uint8)

    pancreas_mask = (label == 1)
    tumor_mask = (label == 2)

    if not np.any(tumor_mask):
        results.append((os.path.basename(path), None, "no tumor"))
        continue

    # Get the shell of voxels immediately surrounding the tumor
    dilated_tumor = ndimage.binary_dilation(tumor_mask, iterations=1)
    boundary_shell = dilated_tumor & ~tumor_mask

    # If any of that shell is background (not pancreas), tumor is exposed
    exposed_voxels = np.sum(boundary_shell & ~pancreas_mask & ~tumor_mask)
    shell_voxels = np.sum(boundary_shell)

    exposure_ratio = exposed_voxels / shell_voxels if shell_voxels > 0 else 0
    fully_enclosed = exposed_voxels == 0

    status = "OK" if fully_enclosed else "LEAK"
    results.append((os.path.basename(path), exposure_ratio, status))
    print(f"{os.path.basename(path)}: exposed={exposure_ratio:.4f} {'ENCLOSED' if fully_enclosed else 'LEAK'}")

print("\nSummary")
n_total = len(results)
n_no_tumor = sum(1 for r in results if r[2] == "no tumor")
n_ok = sum(1 for r in results if r[2] == "OK")
n_leak = sum(1 for r in results if r[2] == "LEAK")
print(f"Total: {n_total}, No tumor: {n_no_tumor}, Fully enclosed: {n_ok}, Leaking: {n_leak}")

if n_leak > 0:
    print("\nCases with exposed tumor boundary:")
    for name, ratio, status in results:
        if status == "LEAK":
            print(f"  {name}: {ratio:.4f} exposed")