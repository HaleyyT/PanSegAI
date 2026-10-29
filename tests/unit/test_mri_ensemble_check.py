import importlib.util
from pathlib import Path
import json

import nibabel as nib
import numpy as np
import pytest

from pansegai.inference.mri_ensemble_check import average_probabilities, check_geometry, load_members


def probs(foreground):
    foreground = np.asarray(foreground, dtype=np.float32).reshape(1, 1, -1)
    return np.stack((1 - foreground, foreground))


def test_probability_mean_is_neither_mask_voting_nor_logit_mean():
    result = average_probabilities([probs([.49, .99]), probs([.49, .2]), probs([.99, .2])])
    assert result.argmax(axis=0).ravel().tolist() == [1, 0]
    assert np.allclose(result[1].ravel(), [1.97/3, 1.39/3])


def test_exact_tie_is_background():
    assert average_probabilities([probs([.5])]*3).argmax(axis=0).item() == 0


@pytest.mark.parametrize('kind', ['count', 'grid', 'nan', 'inf', 'negative', 'above-one', 'sum', 'channels'])
def test_invalid_probability_exports_fail(kind):
    arrays = [probs([.2, .8]) for _ in range(3)]
    if kind == 'count': arrays.pop()
    elif kind == 'grid': arrays[1] = probs([.5])
    elif kind == 'channels': arrays = [a[:1] for a in arrays]
    elif kind == 'nan': arrays[1][0,0,0,0] = np.nan
    elif kind == 'inf': arrays[1][0,0,0,0] = np.inf
    elif kind == 'negative': arrays[1][0,0,0,0] = -1
    elif kind == 'above-one': arrays[1][0,0,0,0] = 1.01
    else: arrays[1][0,0,0,0] = .1
    message = {'count': 'Exactly three fold', 'grid': 'grids differ',
               'channels': 'two native-grid class probability channels'}.get(kind, 'Invalid fold class probabilities')
    with pytest.raises(ValueError, match=message): average_probabilities(arrays)


@pytest.mark.parametrize('kind', ['shape', 'affine', 'label'])
def test_native_grid_errors_fail(tmp_path, kind):
    shape = (3,4,5)
    affine = np.array([[-1.2,0,0,42],[0,1.4,0,-30],[0,0,4.4,7],[0,0,0,1]])
    source = nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine)
    data = np.zeros((3,4,6) if kind == 'shape' else shape, dtype=np.uint8)
    target_affine = affine.copy()
    if kind == 'affine': target_affine[0,3] += 1
    if kind == 'label': data[0,0,0] = 2
    path = tmp_path/'mask.nii.gz'
    nib.save(nib.Nifti1Image(data,target_affine), path)
    with pytest.raises(ValueError, match='binary pancreas mask' if kind == 'label' else 'input NIfTI grid'):
        check_geometry(path, source)


def test_native_oblique_grid_passes(tmp_path):
    affine = np.array([[-1.2,.2,0,42],[.1,1.4,0,-30],[0,0,4.4,7],[0,0,0,1]])
    source = nib.Nifti1Image(np.zeros((3,4,5), dtype=np.uint8), affine)
    path = tmp_path/'mask.nii.gz'; nib.save(source,path)
    assert check_geometry(path,nib.load(path))['max_affine_error'] == 0


def test_native_affine_tolerance_is_absolute_not_relative_to_large_coordinates(tmp_path):
    affine = np.eye(4)
    affine[0, 3] = 1_000_000
    source = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), affine)
    changed = affine.copy()
    changed[0, 3] += 1
    path = tmp_path / 'shifted.nii.gz'
    nib.save(nib.Nifti1Image(np.zeros(source.shape, dtype=np.uint8), changed), path)
    with pytest.raises(ValueError, match='input NIfTI grid'):
        check_geometry(path, source)


@pytest.mark.parametrize('kind', ['fold', 'plans', 'duplicate'])
def test_ensemble_members_must_match_snapshot(monkeypatch, tmp_path, kind):
    import pansegai.inference.mri_ensemble_check as module
    def fake(self):
        fold = int(self.bundle_root.name[-1])
        c = {k:'shared' for k in ('snapshot_sha256','plans_sha256','model_dataset_sha256',
            'dataset_sha256','preprocessing_contract_sha256','frozen_manifest_sha256','target_mapping_version')}
        c.update(fold=fold, checkpoint_final_sha256=str(fold))
        if fold == 1:
            if kind == 'fold': c['fold'] = 0
            elif kind == 'plans': c['plans_sha256'] = 'different'
            else: c['checkpoint_final_sha256'] = '0'
        return c,tmp_path,tmp_path/'checkpoint_final.pth'
    monkeypatch.setattr(module.MRIReviewBackend, '_load_contract', fake)
    message = {'fold': 'folds 0, 1 and 2 once each', 'plans': 'trained configuration or snapshot',
               'duplicate': 'checkpoints must be distinct'}[kind]
    with pytest.raises(ValueError, match=message): load_members(tmp_path)


@pytest.mark.parametrize('seed', [0, 7, 20261029])
def test_probability_mean_preserves_inputs_and_matches_independent_oracle(seed):
    rng = np.random.default_rng(seed)
    foreground = rng.uniform(0, 1, size=(3, 3, 4, 5))
    arrays = [np.stack([1 - p, p]) for p in foreground]
    before = [a.copy() for a in arrays]
    # Float64 oracle is independent of the implementation's float32 accumulator.
    expected = np.mean(np.stack(arrays), axis=0, dtype=np.float64)
    actual = average_probabilities(arrays)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(actual.sum(axis=0), 1, atol=1e-7)
    assert actual.shape == (2, 3, 4, 5)
    for array, original in zip(arrays, before):
        np.testing.assert_array_equal(array, original)
    np.testing.assert_allclose(average_probabilities(arrays[::-1]), actual, rtol=1e-6, atol=1e-7)
