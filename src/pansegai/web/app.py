"""Thin FastAPI adapter for the PanSegAI development-OOF demonstration.

The browser is deliberately not a second inference implementation. Every job
is delegated to the same model-bundle checks, OOF-fold resolver and atomic demo
runner used by the command-line interface.
"""

from __future__ import annotations

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pansegai.inference.backends import NnUNetBackend
from pansegai.inference.deployment import load_inference_deployment
from pansegai.inference.demo import run_demo
from pansegai.inference.model_bundle import (
    ValidatedModelBundle,
    load_and_validate_model_bundle,
    resolve_oof_case,
)


CASE_ID_PATTERN = re.compile(r"^pancreas_[0-9]{3}$")
RESULT_FILES = {
    "prediction.nii.gz",
    "prediction.json",
    "run_metadata.json",
    "metrics.json",
    "overlay_axial.png",
    "overlay_coronal.png",
    "overlay_sagittal.png",
    "demo_summary.md",
    "demo_evidence.zip",
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _safe_upload_name(filename: str | None, label: str) -> str:
    name = Path(filename or "").name
    if not (name.endswith(".nii") or name.endswith(".nii.gz")):
        raise HTTPException(400, f"{label} must be a .nii or .nii.gz file")
    return name


def _copy_upload(upload: UploadFile, destination: Path, *, max_bytes: int) -> None:
    written = 0
    with destination.open("wb") as handle:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(413, "Uploaded NIfTI exceeds the configured size limit")
            handle.write(chunk)
    if written == 0:
        raise HTTPException(400, "Uploaded NIfTI is empty")


def create_app(
    *,
    model_bundle: Path | None = None,
    deployment: Path | None = None,
    split_manifest: Path | None = None,
    output_root: Path | None = None,
    max_upload_mib: int = 1024,
) -> FastAPI:
    """Create a server; absence of model artifacts yields a safe UI-only mode."""
    if deployment is not None and (
        model_bundle is not None or split_manifest is not None
    ):
        raise ValueError("Choose either a deployment or an OOF model bundle.")
    selected_deployment = (
        load_inference_deployment(deployment)
        if deployment is not None else None
    )
    root = _project_root()
    outputs = (output_root or root / "demo_outputs").expanduser().resolve()
    outputs.mkdir(parents=True, exist_ok=True)
    bundle: ValidatedModelBundle | None = None
    configuration_error: str | None = None
    if model_bundle is not None or split_manifest is not None:
        if model_bundle is None or split_manifest is None:
            configuration_error = "Both model bundle and split manifest are required"
        else:
            try:
                bundle = load_and_validate_model_bundle(
                    model_bundle, split_manifest_override=split_manifest
                )
            except (OSError, ValueError) as exc:
                configuration_error = str(exc)

    app = FastAPI(
        title="PanSegAI development OOF demo",
        version="0.1.0",
        description="Research demonstration only; not a clinical service.",
    )
    app.state.bundle = bundle
    app.state.deployment = selected_deployment
    app.state.configuration_error = configuration_error
    app.state.output_root = outputs
    app.state.max_upload_bytes = max_upload_mib * 1024 * 1024
    app.mount("/assets", StaticFiles(directory=root / "prototype" / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(root / "prototype" / "live.html")

    @app.get("/live.css", include_in_schema=False)
    def stylesheet() -> FileResponse:
        return FileResponse(root / "prototype" / "live.css", media_type="text/css")

    @app.get("/live.js", include_in_schema=False)
    def javascript() -> FileResponse:
        return FileResponse(
            root / "prototype" / "live.js", media_type="text/javascript"
        )

    @app.get("/healthz")
    def health() -> dict[str, object]:
        active = app.state.bundle
        deployment = app.state.deployment
        return {
            "deployment": deployment.metadata if deployment else None,
            "inference_endpoint": "/api/infer" if deployment else "/api/demo",
            "status": "ready" if active is not None or deployment is not None else "configuration_required",
            "inference_ready": active is not None or deployment is not None,
            "configuration_error": app.state.configuration_error,
            "run_id": active.run_id if active else None,
            "target_version": active.target_version if active else None,
            "evidence_status": active.evidence_status if active else None,
        }

    @app.post("/api/demo")
    async def demo(
        case_id: str = Form(...),
        device: str = Form("cuda"),
        image: UploadFile = File(...),
        reference: UploadFile = File(...),
    ) -> dict[str, object]:
        active = app.state.bundle
        if active is None:
            raise HTTPException(
                503,
                "Inference is not configured. Start the server with --model-bundle and --split-manifest.",
            )
        if not CASE_ID_PATTERN.fullmatch(case_id):
            raise HTTPException(400, "case_id must use the form pancreas_###")
        if device not in {"cpu", "cuda"}:
            raise HTTPException(400, "device must be cpu or cuda")
        image_name = _safe_upload_name(image.filename, "Image")
        reference_name = _safe_upload_name(reference.filename, "Reference")
        try:
            oof_case = resolve_oof_case(active, case_id, "auto")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        job_id = uuid4().hex
        destination = outputs / job_id
        with TemporaryDirectory(prefix="pansegai-web-upload-") as temporary:
            upload_root = Path(temporary)
            image_path = upload_root / image_name
            reference_path = upload_root / reference_name
            _copy_upload(image, image_path, max_bytes=app.state.max_upload_bytes)
            _copy_upload(reference, reference_path, max_bytes=app.state.max_upload_bytes)
            backend = NnUNetBackend(bundle=active, oof_case=oof_case)
            try:
                artifacts = await run_in_threadpool(
                    run_demo,
                    image_path,
                    reference_path,
                    destination,
                    backend=backend,
                    device=device,
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(500, f"Inference failed: {exc}") from exc

        base = f"/api/results/{job_id}"
        return {
            "job_id": job_id,
            "metrics": artifacts.metrics,
            "prediction_url": f"{base}/prediction.nii.gz",
            "evidence_zip_url": f"{base}/demo_evidence.zip",
            "overlays": {
                "axial": f"{base}/overlay_axial.png",
                "coronal": f"{base}/overlay_coronal.png",
                "sagittal": f"{base}/overlay_sagittal.png",
            },
        }

    @app.get("/api/results/{job_id}/{filename}")
    def result(job_id: str, filename: str) -> FileResponse:
        if not re.fullmatch(r"[0-9a-f]{32}", job_id) or filename not in RESULT_FILES:
            raise HTTPException(404, "Result not found")
        path = outputs / job_id / filename
        if not path.is_file():
            raise HTTPException(404, "Result not found")
        return FileResponse(path, filename=filename)

    from pansegai.web.deployment_routes import register_deployment_routes
    register_deployment_routes(app)
    from pansegai.web.volume_viewer import register_viewer_routes
    register_viewer_routes(app)

    return app
