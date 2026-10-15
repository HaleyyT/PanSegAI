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


@pytest.mark.parametrize('kind', ['count', 'grid', 'nan', 'negative', 'sum', 'channels'])
def test_invalid_probability_exports_fail(kind):
    arrays = [probs([.2, .8]) for _ in range(3)]
    if kind == 'count': arrays.pop()
    elif kind == 'grid': arrays[1] = probs([.5])
    elif kind == 'channels': arrays = [a[:1] for a in arrays]
    elif kind == 'nan': arrays[1][0,0,0,0] = np.nan
    elif kind == 'negative': arrays[1][0,0,0,0] = -1
    else: arrays[1][0,0,0,0] = .1
    with pytest.raises(ValueError): average_probabilities(arrays)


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
    with pytest.raises(ValueError): check_geometry(path, source)


def test_native_oblique_grid_passes(tmp_path):
    affine = np.array([[-1.2,.2,0,42],[.1,1.4,0,-30],[0,0,4.4,7],[0,0,0,1]])
    source = nib.Nifti1Image(np.zeros((3,4,5), dtype=np.uint8), affine)
    path = tmp_path/'mask.nii.gz'; nib.save(source,path)
    assert check_geometry(path,nib.load(path))['max_affine_error'] == 0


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
    with pytest.raises(ValueError): load_members(tmp_path)
