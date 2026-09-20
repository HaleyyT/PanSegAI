"""Inference using a verified, explicitly selected model deployment."""
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from pansegai.inference.backends import BackendResult, NiftiImage
from pansegai.inference.deployment import load_inference_deployment
from pansegai.inference.model_bundle import sha256_file


@dataclass(frozen=True)
class DeploymentBackend:
    configuration: Path

    def predict(self, image: NiftiImage, *, device: str) -> BackendResult:
        if device not in {"cpu", "cuda"}:
            raise ValueError("Device must be cpu or cuda.")

        deployment = load_inference_deployment(self.configuration)
        metadata = deployment.metadata

        if version("nnunetv2") != metadata["nnunet_version"]:
            raise RuntimeError("Installed nnU-Net version differs from the model.")

        import nnunetv2
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        registered = (
            Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer"
            / deployment.artifacts["trainer_source"].name
        )
        expected_hash = metadata["artifacts"]["trainer_source"]["sha256"]
        if not registered.is_file() or sha256_file(registered) != expected_hash:
            raise RuntimeError(
                "Register the matching trainer before inference: "
                "python -m pansegai.training.register_trainer"
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")

        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=(device == "cuda"),
            device=torch.device(device),
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=True,
        )
        predictor.initialize_from_trained_model_folder(
            str(deployment.model_directory),
            use_folds=(metadata["fold"],),
            checkpoint_name=metadata["checkpoint_name"],
        )

        with TemporaryDirectory(prefix="pansegai-deployment-") as directory:
            root = Path(directory)
            inputs, outputs = root / "input", root / "output"
            inputs.mkdir()
            outputs.mkdir()
            nib.save(image, inputs / "scan_0000.nii.gz")
            predictor.predict_from_files(
                str(inputs), str(outputs),
                save_probabilities=False,
                overwrite=False,
                num_processes_preprocessing=1,
                num_processes_segmentation_export=1,
            )
            prediction = outputs / "scan.nii.gz"
            if not prediction.is_file():
                raise RuntimeError("nnU-Net did not export the predicted mask.")
            saved = nib.load(prediction)
            mask = saved.__class__(
                np.asanyarray(saved.dataobj).copy(),
                saved.affine.copy(),
                saved.header.copy(),
            )

        return BackendResult(mask=mask, provenance={
            "name": "nnunetv2",
            "model_id": metadata["model_id"],
            "trainer": metadata["trainer"],
            "prediction_fold": metadata["fold"],
            "checkpoint_name": metadata["checkpoint_name"],
            "checkpoint_sha256": metadata["artifacts"]["checkpoint"]["sha256"],
            "target": metadata["target"],
            "package_version": version("nnunetv2"),
            "torch_version": str(torch.__version__),
            "numpy_version": np.__version__,
            "requested_device": device,
        })
