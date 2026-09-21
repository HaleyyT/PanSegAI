"""Upload endpoint for a configured PanSegAI model."""
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import nibabel as nib
import numpy as np
from fastapi import File, Form, HTTPException, UploadFile

from pansegai.inference.demo import _binary_reference
from pansegai.inference.deployment_backend import DeploymentBackend
from pansegai.inference.io import load_ct_image
from pansegai.inference.model_bundle import sha256_file
from pansegai.inference.runner import run_inference
from pansegai.web.volume_viewer import prepare_viewer


def register_deployment_routes(app):
    from pansegai.web.app import _copy_upload, _safe_upload_name

    busy = Lock()

    @app.post("/api/infer")
    def infer(
        image: UploadFile = File(...),
        reference: UploadFile | None = File(None),
        device: str = Form("cpu"),
    ):
        deployment = app.state.deployment
        if deployment is None:
            raise HTTPException(503, "No PanSegAI deployment configured.")
        if device not in {"cpu", "cuda"}:
            raise HTTPException(400, "Device must be cpu or cuda.")

        image_name = _safe_upload_name(image.filename, "CT")
        reference_name = (
            _safe_upload_name(reference.filename, "Reference")
            if reference is not None else None
        )

        # Known MSD cases must be held out from this model's training.
        match = re.search(r"pancreas_[0-9]{3}(?![0-9])", image_name)
        if match:
            splits = json.loads(deployment.artifacts["splits"].read_text())
            fold = deployment.metadata["fold"]
            if match.group() not in splits[fold]["val"]:
                raise HTTPException(
                    400, "This MSD case is not held out for the selected model."
                )

        if not busy.acquire(blocking=False):
            raise HTTPException(409, "Inference is already running. Try again later.")

        job_id = uuid4().hex
        output = app.state.output_root / job_id
        try:
            with TemporaryDirectory(prefix="pansegai-upload-") as temporary:
                uploads = Path(temporary)
                image_path = uploads / "image" / image_name
                image_path.parent.mkdir()
                _copy_upload(
                    image, image_path, max_bytes=app.state.max_upload_bytes
                )
                ct = load_ct_image(image_path)
                reference_data = None
                reference_hash = None
                if reference is not None:
                    reference_path = uploads / "reference" / reference_name
                    reference_path.parent.mkdir()
                    _copy_upload(
                        reference, reference_path,
                        max_bytes=app.state.max_upload_bytes,
                    )
                    _, reference_data = _binary_reference(reference_path, ct)
                    reference_hash = sha256_file(reference_path)

                output.mkdir()
                run = run_inference(
                    image_path, output / "prediction.nii.gz",
                    backend=DeploymentBackend(deployment.config_path),
                    device=device,
                )
                prediction = np.asarray(
                    nib.load(run.mask_path).dataobj, dtype=bool
                )
                metrics = {
                    "case_id": match.group() if match else "uploaded_scan",
                    "model_id": deployment.metadata["model_id"],
                    "prediction_fold": deployment.metadata["fold"],
                    "dice": None,
                    "iou": None,
                    "reference_available": reference_data is not None,
                    "reference_sha256": reference_hash,
                    "prediction_empty": not bool(prediction.any()),
                }
                if reference_data is not None:
                    intersection = int((prediction & reference_data).sum())
                    total = int(prediction.sum()) + int(reference_data.sum())
                    union = int((prediction | reference_data).sum())
                    metrics["dice"] = 2 * intersection / total
                    metrics["iou"] = intersection / union

                viewer = prepare_viewer(ct, output)
                (output / "metrics.json").write_text(
                    json.dumps(metrics, indent=2) + "\n"
                )

            base = f"/api/results/{job_id}"
            return {
                "job_id": job_id,
                "viewer": {**viewer, "url_prefix": f"/api/volume/{job_id}"},
                "metrics": metrics,
                "prediction_url": f"{base}/prediction.nii.gz",
                "provenance_url": f"{base}/prediction.json",
                "metrics_url": f"{base}/metrics.json",
            }
        except (ValueError, OSError, RuntimeError) as exc:
            if output.exists():
                shutil.rmtree(output)
            status = 400 if isinstance(exc, ValueError) else 500
            raise HTTPException(status, str(exc)) from exc
        finally:
            busy.release()
