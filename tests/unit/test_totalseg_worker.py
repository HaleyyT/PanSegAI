"""The web adapter delegates expensive work to its cancellable worker."""
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from pansegai.inference.backends import TotalSegmentatorBackend
from pansegai.inference.cancellation import RunCancellation, InferenceCancelled
import pytest


def test_worker_route_preserves_device_fast_and_mask():
    image=nib.Nifti1Image(np.ones((3,4,5),dtype=np.int16),np.eye(4))
    class FakeCancellation(RunCancellation):
        def run(self,args,*,env):
            assert args[1:3]==['-m','pansegai.inference.total_worker']
            assert args[-2:]==['cuda','--fast']
            root=Path(args[3])
            nib.save(image,root/'mask.nii.gz')
            (root/'backend.json').write_text(json.dumps({'name':'totalsegmentator','settings':{'fast':True}}))
    result=TotalSegmentatorBackend(fast=True,cancellation=FakeCancellation()).predict(image,device='cuda')
    assert result.mask.shape==image.shape
    assert result.provenance['settings']['fast']


def test_cancelled_worker_returns_no_mask():
    cancellation=RunCancellation()
    cancellation.event.set()
    image=nib.Nifti1Image(np.zeros((3,4,5),dtype=np.int16),np.eye(4))
    with pytest.raises(InferenceCancelled):
        TotalSegmentatorBackend(cancellation=cancellation).predict(image,device='cpu')



def test_mri_worker_passes_task_and_reads_native_mask():
    image=nib.Nifti1Image(np.ones((3,4,5),dtype=np.int16),np.eye(4))
    class FakeCancellation(RunCancellation):
        def run(self,args,*,env):
            assert args[-2:]==['--task','total_mr']
            assert '--fast' not in args
            root=Path(args[3]);nib.save(image,root/'mask.nii.gz')
            (root/'backend.json').write_text(json.dumps({'name':'totalsegmentator','settings':{'task':'total_mr'}}))
    result=TotalSegmentatorBackend(task='total_mr',cancellation=FakeCancellation()).predict(image,device='cpu')
    assert result.provenance['settings']['task']=='total_mr'
    assert result.mask.shape==image.shape
