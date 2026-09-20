from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import nibabel as nib
import numpy as np

from pansegai.inference import deployment_backend as backend
from pansegai.inference.model_bundle import sha256_file


def test_deployment_predicts_selected_fold_and_preserves_output(tmp_path, monkeypatch):
    trainer_name = "TestTrainer"
    registered = tmp_path / "training/nnUNetTrainer/TestTrainer.py"
    registered.parent.mkdir(parents=True)
    registered.write_text("# test trainer\n")
    model = tmp_path / "model"
    calls = {}

    deployment = SimpleNamespace(
        model_directory=model,
        artifacts={"trainer_source": registered},
        metadata={
            "model_id": "test-fold0-v1",
            "trainer": trainer_name,
            "fold": 0,
            "checkpoint_name": "checkpoint_final.pth",
            "target": "pancreas_parenchyma",
            "nnunet_version": "2.8.1",
            "artifacts": {
                "trainer_source": {"sha256": sha256_file(registered)},
                "checkpoint": {"sha256": "a" * 64},
            },
        },
    )
    monkeypatch.setattr(backend, "load_inference_deployment", lambda _: deployment)
    monkeypatch.setattr(backend, "version", lambda _: "2.8.1")

    fake_torch = ModuleType("torch")
    fake_torch.__version__ = "test"
    fake_torch.device = lambda value: value
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_nnunet = ModuleType("nnunetv2")
    fake_nnunet.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "nnunetv2", fake_nnunet)
    inference = ModuleType("nnunetv2.inference")
    inference.__path__ = []
    monkeypatch.setitem(sys.modules, "nnunetv2.inference", inference)

    class Predictor:
        def __init__(self, **kwargs):
            calls["settings"] = kwargs

        def initialize_from_trained_model_folder(self, folder, **kwargs):
            calls["model"] = (folder, kwargs)

        def predict_from_files(self, inputs, outputs, **kwargs):
            calls["export"] = kwargs
            image = nib.load(Path(inputs) / "scan_0000.nii.gz")
            mask = np.zeros(image.shape, dtype=np.uint8)
            mask[1, 1, 1] = 1
            nib.save(nib.Nifti1Image(mask, image.affine), Path(outputs) / "scan.nii.gz")
            calls["temporary_output"] = Path(outputs)

    module = ModuleType("nnunetv2.inference.predict_from_raw_data")
    module.nnUNetPredictor = Predictor
    monkeypatch.setitem(sys.modules, module.__name__, module)

    affine = np.diag([0.8, 0.8, 2.5, 1.0])
    image = nib.Nifti1Image(np.zeros((3, 4, 5), dtype=np.float32), affine)
    result = backend.DeploymentBackend(tmp_path / "config.json").predict(
        image, device="cpu"
    )

    assert calls["model"] == (
        str(model), {"use_folds": (0,), "checkpoint_name": "checkpoint_final.pth"}
    )
    assert calls["settings"]["perform_everything_on_device"] is False
    assert calls["export"]["num_processes_segmentation_export"] == 1
    assert not calls["temporary_output"].exists()
    np.testing.assert_allclose(result.mask.affine, affine)
    assert np.asanyarray(result.mask.dataobj).sum() == 1
    assert result.provenance["model_id"] == "test-fold0-v1"
    assert result.provenance["checkpoint_sha256"] == "a" * 64
