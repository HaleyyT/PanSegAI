"""Thin browser wrapper around the guarded fold-2 nnU-Net demo pipeline."""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from threading import Lock
from time import perf_counter
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from pansegai.inference.backends import NNUNetV2Backend, choose_device
from pansegai.inference.demo import (
    live_binary_metrics,
    prediction_metrics,
    map_reference_labels,
    per_class_dice,
    render_demo_views,
)
from pansegai.inference.fold2 import (
    validate_fold2_demo_reference,
    validate_fold2_demo_request,
)
from pansegai.inference.runner import run_inference
from pansegai.inference.cancellation import RunCancellation, InferenceCancelled
from pansegai.inference.uploads import classify_upload, validate_case_id
from pansegai.web.slice_stack import export_slice_stack


def device_options() -> list[dict[str, object]]:
    """Report devices available to this server's nnU-Net runtime."""
    options = []
    for value, label in (("auto", "Auto (CUDA → Apple MPS → CPU)"),
                         ("cuda", "CUDA GPU"), ("mps", "Apple GPU (MPS)"),
                         ("cpu", "CPU")):
        try:
            resolved = choose_device(value, allow_mps=True)
            options.append({"value": value, "label": label, "available": True,
                            "resolved": resolved, "reason": None})
        except (RuntimeError, ValueError) as exc:
            options.append({"value": value, "label": label, "available": False,
                            "resolved": None, "reason": str(exc)})
    return options


def _page() -> str:
    return """<!doctype html><meta charset='utf-8'><title>PanSegAI fold-2 demo</title>
<style>body{font:16px system-ui;margin:32px auto;max-width:960px;background:#101720;color:#eaf5f3}input,button{width:100%;padding:10px;margin:5px 0 16px}button{background:#00a88f;color:white;border:0;font-weight:bold}.warning{color:#ffd166}.error{color:#ff8392}img{max-width:100%;margin:14px 0;border:1px solid #466}</style>
<h1>PanSegAI</h1><p class='warning'>Research demonstration only · fold-2 development validation · not clinical use</p>
<p id='health'>Checking server…</p><form id='form'><label>Development case ID</label><input name='case_id' value='pancreas_004' required>
<label>CT NIfTI</label><input name='image' type='file' required>
<label>Reference label NIfTI (optional; enables metrics)</label><input name='reference' type='file'>
<button>Run live segmentation</button></form><div id='result'></div>
<script>const h=document.querySelector('#health'),f=document.querySelector('#form'),r=document.querySelector('#result');
fetch('/healthz').then(x=>x.json()).then(x=>h.textContent=x.ready?`Ready: ${x.target_version} · ${x.evidence_status}`:`Not ready: ${x.error}`).catch(()=>h.textContent='Server unavailable.');
f.onsubmit=async e=>{e.preventDefault();r.textContent='Validating scan and running inference…';let x=await fetch('/api/infer',{method:'POST',body:new FormData(f)}),j=await x.json();if(!x.ok){r.innerHTML=`<p class='error'>${j.detail}</p>`;return}let m=j.metrics?`<pre>${JSON.stringify(j.metrics,null,2)}</pre>`:'<p>No reference was provided, so no metric is reported.</p>';r.innerHTML=`<h2>Result</h2>${m}<img src='${j.axial}'><img src='${j.coronal}'><img src='${j.sagittal}'><p><a href='${j.viewer}' target='_blank'>Open viewer</a> · <a href='${j.mask}'>Download mask</a></p>`};</script>"""


def _save_upload(upload: UploadFile, destination: Path) -> Path:
    name = Path(upload.filename or "").name
    if not name.lower().endswith((".nii", ".nii.gz")):
        raise HTTPException(400, "Upload must be a .nii or .nii.gz file.")
    # Preserve the original encoding and bytes for both nibabel and hash guards.
    suffix = ".nii.gz" if name.lower().endswith(".nii.gz") else ".nii"
    destination = destination.with_name(destination.name.removesuffix(".nii.gz") + suffix)
    with destination.open("wb") as file:
        shutil.copyfileobj(upload.file, file)
    if destination.stat().st_size == 0:
        raise HTTPException(400, "Upload is empty.")
    return destination


def create_fold2_app(
    *,
    model_root: Path,
    protocol_manifest: Path,
    output_root: Path,
    device: str = "cuda",
    preprocessing_workers: int = 1,
    export_workers: int = 1,
    disable_tta: bool = False,
) -> FastAPI:
    """Create a one-model browser app; model selection is explicit at launch."""
    outputs = output_root.expanduser().resolve()
    outputs.mkdir(parents=True, exist_ok=True)
    packaged = Path(__file__).resolve().parent / "static"
    prototype = packaged if packaged.is_dir() else Path(__file__).resolve().parents[3] / "prototype"
    contract_path = model_root.expanduser().resolve() / "fold_2_run_contract.json"
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        NNUNetV2Backend(model_root)._load_contract()
        configured_error: str | None = None
    except (OSError, ValueError, RuntimeError) as exc:
        contract, configured_error = {}, str(exc)
    inference_lock = Lock()
    state_lock = Lock()
    active_run: tuple[str, RunCancellation] | None = None
    app = FastAPI(title="PanSegAI fold-2 research demo")
    # The polished prototype is served separately during local demos on port
    # 4173. Limit browser access to that local origin rather than allowing an
    # arbitrary website to submit scans to this research-only service.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:4173", "http://localhost:4173"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.mount("/assets", StaticFiles(directory=prototype / "assets"), name="assets")
    app.mount("/results", StaticFiles(directory=outputs), name="results")

    @app.get("/", include_in_schema=False)
    @app.get("/live.html", include_in_schema=False)
    def index() -> FileResponse:
        """Serve the existing research console from the same origin as inference."""
        return FileResponse(prototype / "live.html")

    @app.get("/live.css", include_in_schema=False)
    def stylesheet() -> FileResponse:
        return FileResponse(prototype / "live.css", media_type="text/css")

    @app.get("/live.js", include_in_schema=False)
    def javascript() -> FileResponse:
        return FileResponse(prototype / "live.js", media_type="text/javascript")

    @app.get("/healthz")
    def health() -> dict[str, object]:
        return {"ready": configured_error is None, "error": configured_error, "target_version": contract.get("target_mapping_version"), "evidence_status": "FOLD_2_MODEL; GENERAL_OR_VERIFIED_UPLOAD", "device": device, "test_time_augmentation_enabled": not disable_tta, "devices": device_options()}

    @app.get("/api/results")
    def saved_results() -> list[dict[str, str]]:
        records = []
        for path in sorted(outputs.glob("*/response.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(path.read_text())
                if isinstance(data, dict) and data.get("case_id"):
                    records.append({"url": f"/api/results/{path.parent.name}", "label": f"{data['case_id']} · saved {path.parent.name}"})
            except (OSError, ValueError):
                continue
        return records

    @app.get("/api/results/{job_id}")
    def saved_result(job_id: str) -> dict[str, object]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
            raise HTTPException(404, "Saved result not found.")
        folder = outputs / job_id
        try:
            data = json.loads((folder / "response.json").read_text())
            metrics = data.get("metrics") or {}
            # Older reference-free records omitted measurements. Derive them
            # from the saved prediction, without rerunning or inventing scores.
            if "prediction_volume_ml" not in metrics and (folder / "prediction.nii.gz").is_file():
                data["metrics"] = {**prediction_metrics(folder / "prediction.nii.gz"), **metrics}
            return data
        except FileNotFoundError as exc:
            raise HTTPException(404, "Saved result not found.") from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(400, "Saved result could not be read.") from exc

    @app.get("/api/infer/{token}/status")
    def run_status(token: str) -> dict[str, object]:
        with state_lock:
            matches = active_run is not None and active_run[0] == token
            return {"active": matches, "cancelling": bool(matches and active_run[1].event.is_set())}

    @app.post("/api/infer/{token}/cancel")
    def cancel_run(token: str) -> dict[str, str]:
        with state_lock:
            if active_run is None or active_run[0] != token:
                raise HTTPException(409, "This run is not active. It may still be uploading or already finished.")
            active_run[1].event.set()
        return {"status": "cancelling"}

    @app.post("/api/infer")
    def infer(case_id: str = Form(...), image: UploadFile = File(...), reference: UploadFile | None = File(None), requested_device: str | None = Form(None, alias="device"), mode: str = Form("verified"), tta: bool | None = Form(None), run_token: str | None = Form(None)) -> dict[str, object]:
        nonlocal active_run
        if run_token is not None and not re.fullmatch(r"[a-f0-9-]{32,36}", run_token):
            raise HTTPException(400, "Invalid run token.")
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(409, "An inference is already running. Wait for it to finish.")
        cancellation = RunCancellation()
        with state_lock:
            active_run = (run_token or uuid4().hex, cancellation)
        destination: Path | None = None
        try:
            if configured_error is not None:
                raise HTTPException(503, f"Model configuration is invalid: {configured_error}")
            try:
                resolved_device = choose_device(requested_device if requested_device is not None else device, allow_mps=True)
            except (RuntimeError, ValueError) as exc:
                raise HTTPException(400, str(exc)) from exc
            tta_enabled = not disable_tta if tta is None else tta
            started = perf_counter()
            job_id = uuid4().hex
            destination = outputs / job_id
            with TemporaryDirectory(prefix="pansegai-web-") as temporary:
                scratch = Path(temporary)
                image_path = scratch / "image.nii.gz"
                image_path = _save_upload(image, image_path)
                reference_path: Path | None = None
                if reference is not None and reference.filename:
                    reference_path = scratch / "reference.nii.gz"
                    reference_path = _save_upload(reference, reference_path)
                try:
                    cancellation.check()
                    validate_case_id(case_id)
                    if mode == "verified":
                        verified = validate_fold2_demo_request(input_path=image_path, model_root=model_root, protocol_manifest=protocol_manifest, case_id=case_id)
                        if reference_path is not None:
                            validate_fold2_demo_reference(reference_path, verified.manifest_row)
                        active_contract = verified.contract
                        upload_context = {"mode": "verified", "training_exposure": "HELD_OUT_BY_FOLD_2", "dataset": "MSD Task07", "source_identity": "FROZEN_BYTE_MATCH"}
                    elif mode == "general":
                        active_contract = contract
                        upload_context = classify_upload(image_path, case_id=case_id, original_filename=image.filename or "", protocol_manifest=protocol_manifest, contract=contract)
                    else:
                        raise ValueError("Upload mode must be general or verified.")
                    mapped_reference: Path | None = None
                    if reference_path is not None:
                        mapped_reference = map_reference_labels(reference_path=reference_path, image_path=image_path, target_mapping=dict(active_contract["target_mapping"]), output_path=scratch / "mapped_reference.nii.gz")
                    upload_context["reference_identity"] = ("FROZEN_BYTE_MATCH" if mode == "verified" else "USER_SUPPLIED_GEOMETRY_AND_LABELS_CHECKED") if reference_path is not None else "NOT_PROVIDED"
                    backend = NNUNetV2Backend(
                        model_root,
                        demo_case_id=case_id if mode == "verified" else None,
                        preprocessing_workers=preprocessing_workers,
                        export_workers=export_workers,
                        disable_tta=not tta_enabled,
                        cancellation=cancellation,
                    )
                    prediction = scratch / "prediction.nii.gz"
                    logging.getLogger("uvicorn.error").info("Starting fold-2 inference: case=%s device=%s tta=%s job=%s", case_id, resolved_device, tta_enabled, job_id)
                    cancellation.check()
                    run_inference(image_path, prediction, backend=backend, device=resolved_device)
                    cancellation.check()
                    metadata_path = prediction.with_name("prediction.json")
                    run_metadata = json.loads(metadata_path.read_text())
                    run_metadata["upload_context"] = upload_context
                    metadata_path.write_text(json.dumps(run_metadata, indent=2) + "\n")
                    names = {1: "pancreas + tumour union"} if len(set(dict(active_contract["target_mapping"]).values())) == 2 else {1: "pancreas", 2: "tumour"}
                    render_demo_views(image_path=image_path, prediction_path=prediction, reference_path=mapped_reference, output_dir=destination, title=f"PanSegAI | {active_contract['target_mapping_version']} | {case_id}", target_name=str(active_contract["target_mapping_version"]), label_names=names, run_metadata_path=prediction.with_name("prediction.json"))
                    cancellation.check()
                    slice_stack = export_slice_stack(image_path, prediction, mapped_reference, destination)
                    cancellation.check()
                    shutil.copy2(prediction, destination / "prediction.nii.gz")
                    shutil.copy2(prediction.with_name("prediction.json"), destination / "prediction.json")
                    metrics: dict[str, object] = prediction_metrics(prediction) if mapped_reference is None else {}
                    if mapped_reference is not None:
                        labels = frozenset(int(value) for value in dict(active_contract["target_mapping"]).values())
                        # This supplements Dice with the v1 physical-space metrics
                        # required for an honest one-case demonstration. NSD remains
                        # explicitly absent until a prospective tolerance is frozen.
                        metrics = live_binary_metrics(prediction, mapped_reference)
                        metrics.update(per_class_dice(prediction, mapped_reference, labels))
                    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
                except InferenceCancelled:
                    raise
                except (OSError, RuntimeError, ValueError) as exc:
                    if destination.exists():
                        shutil.rmtree(destination)
                    raise HTTPException(400, str(exc)) from exc
            base = f"/results/{job_id}"
            metadata = json.loads((destination / "prediction.json").read_text())
            response = {"reference_present": reference_path is not None, "upload_context": upload_context, "result_kind": "fresh", "runtime_seconds": round(perf_counter() - started, 3), "provenance": metadata, "metadata": f"{base}/prediction.json", "device": resolved_device, "requested_device": requested_device if requested_device is not None else device, "slice_stack": {**slice_stack, "base_url": f"{base}/slices"}, "case_id": case_id, "metrics": metrics, "mask": f"{base}/prediction.nii.gz", "viewer": f"{base}/index.html", "axial": f"{base}/overlay_axial.png", "coronal": f"{base}/overlay_coronal.png", "sagittal": f"{base}/overlay_sagittal.png"}
            with state_lock:
                cancellation.check()
                (destination / "response.json").write_text(json.dumps(response, indent=2) + "\n")
                active_run = None
            logging.getLogger("uvicorn.error").info("Completed fold-2 inference: job=%s total_seconds=%s", job_id, response["runtime_seconds"])
            return response
        except InferenceCancelled as exc:
            if destination is not None and destination.exists():
                shutil.rmtree(destination)
            raise HTTPException(499, str(exc)) from exc
        finally:
            with state_lock:
                active_run = None
            inference_lock.release()

    return app
