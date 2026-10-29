"""Risk-based contracts: exact boundaries, independent expected values, no private data."""
import json

import nibabel as nib
import numpy as np
import pytest

from pansegai.evaluation import acceptance
from pansegai.inference import runner
from pansegai.inference.backends import BackendResult


def saved_pair(tmp_path, left, right):
    """Synthetic CPU/CUDA receipts, not actual hardware equivalence evidence."""
    image = tmp_path / 'image.nii.gz'
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.int16), np.eye(4)), image)
    paths = []
    for device, data in [('cpu', left), ('cuda', right)]:
        mask = tmp_path / f'{device}.nii.gz'
        nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.uint8).reshape(2, 2, 2), np.eye(4)), mask)
        record = {'status': 'success', 'modality': 'CT', 'resolved_device': device,
            'input': {'path': str(image), 'sha256': acceptance.digest(image),
                      'shape': [2, 2, 2], 'affine': np.eye(4).tolist()},
            'output': {'mask_path': str(mask), 'sha256': acceptance.digest(mask), 'shape': [2, 2, 2]},
            'runtime_seconds': {'total_until_metadata': 20.0},
            'backend': {'checkpoint_sha256': 'a' * 64, 'target_mapping': {'0': 0, '1': 1},
                        'test_time_augmentation_enabled': True}}
        path = tmp_path / f'{device}.json'
        path.write_text(json.dumps(record))
        paths.append(path)
    return paths


@pytest.mark.parametrize('budget,status', [(19.999, 'FAIL'), (20.0, 'PASS'), (20.001, 'PASS')])
def test_runtime_budget_boundary_is_inclusive(tmp_path, budget, status):
    path, _ = saved_pair(tmp_path, [0] * 8, [0] * 8)
    result = acceptance.verify_saved_run(path, max_runtime_seconds=budget)
    assert result['status'] == result['runtime']['status'] == status
    assert result['runtime']['seconds'] == 20.0
    assert result['device_consistency']['status'] == 'NOT_EVALUATED'


@pytest.mark.parametrize('threshold,status', [(0.499, 'PASS'), (0.5, 'PASS'), (0.501, 'FAIL')])
def test_device_dice_uses_overlap_not_voxel_accuracy_and_inclusive_threshold(tmp_path, threshold, status):
    # Intersection=1, each foreground=2: Dice=0.5; voxel accuracy=0.75.
    path, other = saved_pair(tmp_path, [1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0, 0, 0])
    result = acceptance.verify_saved_run(path, comparison_metadata=other, minimum_mask_dice=threshold)
    assert result['status'] == result['device_consistency']['status'] == status
    assert result['device_consistency']['mask_dice'] == 0.5
    assert result['device_consistency']['bitwise_equal'] is False


@pytest.mark.parametrize('left,right,score', [([0] * 8, [0] * 8, 1.0),
    ([0] * 8, [1] * 8, 0.0), ([1] * 8, [1] * 8, 1.0)])
def test_device_dice_empty_and_full_masks_keep_denominator(tmp_path, left, right, score):
    path, other = saved_pair(tmp_path, left, right)
    result = acceptance.verify_saved_run(path, comparison_metadata=other)
    assert result['device_consistency']['mask_dice'] == score
    assert result['status'] == ('PASS' if score == 1 else 'FAIL')


@pytest.mark.parametrize('section,field,value,message', [
    ('input', 'sha256', '0' * 64, 'input file is missing or its recorded hash changed'),
    ('output', 'sha256', '0' * 64, 'output file is missing or its recorded hash changed'),
    ('input', 'shape', [2, 2, 3], 'Recorded shape differs'),
    ('output', 'shape', [2, 2, 3], 'Recorded shape differs'),
    ('input', 'affine', (np.eye(4) * 2).tolist(), 'Recorded input affine differs'),
    ('runtime_seconds', 'total_until_metadata', -1, 'Invalid recorded runtime'),
    ('runtime_seconds', 'total_until_metadata', float('nan'), 'Invalid recorded runtime'),
])
def test_saved_receipt_rejects_specific_corruption(tmp_path, section, field, value, message):
    path, _ = saved_pair(tmp_path, [0] * 8, [0] * 8)
    record = json.loads(path.read_text())
    record[section][field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=message):
        acceptance.verify_saved_run(path)


def test_expected_input_hash_rejects_before_backend_and_preserves_input(tmp_path):
    image = tmp_path / 'image.nii.gz'
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.int16), np.eye(4)), image)
    original = image.read_bytes()
    class ForbiddenBackend:
        def predict(self, *args, **kwargs):
            pytest.fail('Changed input must never reach inference')
    with pytest.raises(ValueError, match='Input image changed after its modality declaration'):
        runner.run_inference(image, tmp_path / 'mask.nii.gz', backend=ForbiddenBackend(),
                             device='cpu', expected_input_sha256='0' * 64)
    assert image.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ['image.nii.gz']


def test_output_created_during_inference_is_not_clobbered(tmp_path):
    image = tmp_path / 'image.nii.gz'
    output = tmp_path / 'mask.nii.gz'
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.int16), np.eye(4)), image)
    class RacingBackend:
        def predict(self, scan, *, device):
            output.write_bytes(b'created by another user while predictor ran')
            return BackendResult(nib.Nifti1Image(np.zeros(scan.shape, dtype=np.uint8), scan.affine), {})
    with pytest.raises(ValueError, match='overwrite'):
        runner.run_inference(image, output, backend=RacingBackend(), device='cpu')
    assert output.read_bytes() == b'created by another user while predictor ran'
    assert not output.with_suffix('').with_suffix('.json').exists()
    assert not list(tmp_path.glob('.pansegai-*')), 'Failed publication must clean staging only'
