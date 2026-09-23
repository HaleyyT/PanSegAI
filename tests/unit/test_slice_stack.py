import json
import nibabel as nib
import numpy as np
import pytest
from PIL import Image
from pansegai.web.slice_stack import export_slice_stack


def volumes(tmp_path, affine=None, empty=False):
    affine = np.diag([2., 3., 4., 1.]) if affine is None else affine
    ct = np.full((4, 5, 3), -160, dtype=np.float32)
    ct[1, 2, 1] = 240
    mask = np.zeros(ct.shape, dtype=np.uint8)
    if not empty:
        mask[1, 2, 1] = 1
    paths = [tmp_path / n for n in ('ct.nii.gz', 'pred.nii.gz', 'ref.nii.gz')]
    for path, data in zip(paths, [ct, mask, mask]):
        nib.save(nib.Nifti1Image(data, affine), path)
    out = tmp_path / 'out'
    out.mkdir()
    return paths, out


def test_all_slices_and_aligned_layers(tmp_path):
    paths, out = volumes(tmp_path)
    m = export_slice_stack(*paths, out)
    assert m['count'] == 3 and m['initial_index'] == 1
    assert m['prediction_voxels_by_slice'] == [0, 1, 0]
    assert m['display_aspect'] == pytest.approx(8 / 15)
    assert len(list((out / 'slices').glob('*.png'))) == 9
    ct = np.array(Image.open(out / 'slices/0001_ct.png'))
    pred = np.array(Image.open(out / 'slices/0001_prediction.png'))
    ref = np.array(Image.open(out / 'slices/0001_reference.png'))
    assert ct.shape == (5, 4)
    assert ct[2, 1] == 255
    assert pred[2, 1].tolist() == [155, 114, 255, 255]
    assert ref[2, 1].tolist() == [39, 201, 184, 255]
    assert pred[0, 0, 3] == 0
    assert json.loads((out / 'slice_manifest.json').read_text()) == m


def test_flipped_orientation_keeps_ct_and_mask_aligned(tmp_path):
    paths, out = volumes(tmp_path, np.diag([-2., -3., -4., 1.]))
    m = export_slice_stack(*paths, out)
    ct = np.array(Image.open(out / 'slices/0001_ct.png'))
    pred = np.array(Image.open(out / 'slices/0001_prediction.png'))
    assert np.array_equal(ct == 255, pred[:, :, 3] > 0)
    assert m['orientation'] == 'RAS'


def test_empty_prediction_and_missing_reference(tmp_path):
    paths, out = volumes(tmp_path, empty=True)
    m = export_slice_stack(paths[0], paths[1], None, out)
    assert m['initial_index'] == 1
    assert not m['reference_present']
    assert m['reference_voxels_by_slice'] is None
    assert len(list((out / 'slices').glob('*.png'))) == 6


def test_rejects_misaligned_mask(tmp_path):
    paths, out = volumes(tmp_path)
    nib.save(nib.Nifti1Image(np.zeros((4, 5, 3)), np.eye(4)), paths[1])
    with pytest.raises(ValueError):
        export_slice_stack(*paths, out)
    assert not (out / 'slices').exists()
