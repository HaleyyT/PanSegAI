"""Optional real-hardware acceptance; never simulate a CUDA pass."""
import os
from pathlib import Path
import pytest
from pansegai.evaluation.acceptance import verify_saved_run

@pytest.mark.gpu
def test_real_cpu_cuda_saved_run_consistency():
    cpu=os.environ.get('PANSEGAI_CPU_RUN_METADATA');cuda=os.environ.get('PANSEGAI_CUDA_RUN_METADATA')
    if not cpu or not cuda:pytest.skip('Supply matched CPU/CUDA metadata after real inference on both devices.')
    threshold=float(os.environ.get('PANSEGAI_DEVICE_MINIMUM_DICE','0.999'))
    r=verify_saved_run(Path(cpu),comparison_metadata=Path(cuda),minimum_mask_dice=threshold)
    assert r['status']=='PASS',r
