"""Synthetic client acceptance: real file IO/CLI, no private clinical inputs."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pansegai.cli.main import main
from pansegai.evaluation.acceptance import verify_saved_run
from pansegai.inference.backends import BackendResult
from pansegai.inference.runner import run_inference

pytestmark = pytest.mark.acceptance


class SyntheticBackend:
    def predict(self, image, *, device):
        mask = (np.asarray(image.dataobj) > 0).astype(np.uint8)
        return BackendResult(nib.Nifti1Image(mask, image.affine),
                             {'name': 'synthetic-acceptance', 'requested_device': device})


@pytest.mark.integration
@pytest.mark.regression
def test_publish_verify_cli_and_tamper_rejection(tmp_path):
    image = tmp_path / 'synthetic.nii.gz'
    data = np.zeros((8, 9, 10), dtype=np.int16)
    data[2:6, 2:7, 3:8] = 1
    nib.save(nib.Nifti1Image(data, np.diag([0.8, 0.9, 2.5, 1])), image)
    artifacts = run_inference(image, tmp_path / 'mask.nii.gz', backend=SyntheticBackend(), device='cpu')
    report = tmp_path / 'acceptance.json'
    assert main(['verify-run', '--metadata', str(artifacts.metadata_path), '--output', str(report)]) == 0
    assert json.loads(report.read_text())['status'] == 'PASS'
    assert verify_saved_run(artifacts.metadata_path)['runtime']['status'] == 'NOT_EVALUATED'
    original = artifacts.mask_path.read_bytes()
    with pytest.raises(ValueError, match='overwrite'):
        run_inference(image, artifacts.mask_path, backend=SyntheticBackend(), device='cpu')
    assert artifacts.mask_path.read_bytes() == original
    artifacts.mask_path.write_bytes(original + b'tampered')
    with pytest.raises(ValueError, match='hash'):
        verify_saved_run(artifacts.metadata_path)


@pytest.mark.ml_smoke
def test_cpu_model_forward_backward_is_finite_and_shape_preserving():
    torch = pytest.importorskip('torch', reason='Synthetic CPU ML smoke requires the client torch environment')
    # A tiny, freshly initialised synthetic network, NOT the delivered checkpoint.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261029)
        model = torch.nn.Conv3d(1, 2, kernel_size=3, padding=1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        image = torch.randn(1, 1, 4, 5, 6)
        labels = torch.zeros(1, 4, 5, 6, dtype=torch.long)
        logits = model(image)
        assert tuple(logits.shape) == (1, 2, 4, 5, 6)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert set(model(image).argmax(1).unique().tolist()) <= {0, 1}
