"""Thin browser wrapper around the guarded fold-2 nnU-Net demo pipeline."""

from __future__ import annotations

import json
import hashlib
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

from pansegai.inference.backends import NNUNetV2Backend, TotalSegmentatorBackend, choose_device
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
from pansegai.inference.mri import MRIReviewBackend, validate_mri_review_request
from pansegai.inference.mri_release import MRIReleaseBackend, load_release_policy, classify_mri_upload
from pansegai.inference.runner import run_inference
from pansegai.inference.registry import model_catalog, require_web_selection, total_adapter_ready
from pansegai.inference.cancellation import RunCancellation, InferenceCancelled
from pansegai.inference.uploads import classify_upload, validate_case_id
from pansegai.web.slice_stack import export_slice_stack
from pansegai.web.surface import mount_surface_routes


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
    mri_review: bool = False,
    mri_release_policy: Path | None = None,
    shared_inference_lock: object | None = None,
    default_inference_strategy: str = 'single',
) -> FastAPI:
    """Create a one-model browser app; model selection is explicit at launch."""
    from pansegai.inference.frozen import is_frozen_bundle, load_binding, FrozenBackend, frozen_catalog
    frozen_release = is_frozen_bundle(model_root)
    from pansegai.inference.client_models import comparator_root, comparator_catalog, verify_comparator
    from pansegai.inference.pretrained import PackagedTotalSegmentatorBackend
    comparator = comparator_catalog(model_root, 'MRI_T2' if mri_review else 'CT') if frozen_release else None
    mri_release = mri_review and mri_release_policy is not None
    if default_inference_strategy not in {'single','ensemble'} or (default_inference_strategy=='ensemble' and not mri_release):
        raise ValueError('Configured ensemble default requires the MRI research release.')
    if mri_release_policy is not None and not mri_review:
        raise ValueError('MRI release policy cannot configure a CT server.')
    outputs = output_root.expanduser().resolve()
    outputs.mkdir(parents=True, exist_ok=True)
    packaged = Path(__file__).resolve().parent / "static"
    prototype = packaged if packaged.is_dir() else Path(__file__).resolve().parents[3] / "prototype"
    contract_path = model_root.expanduser().resolve() / ("mri_review_contract.json" if mri_review else "fold_2_run_contract.json")
    try:
        if frozen_release:
            if disable_tta or mri_release_policy is not None:
                raise ValueError('An option conflicts with the frozen recipe.')
            contract, _, _ = load_binding(model_root, check_runtime=True)
            if contract['modality'] != ('MRI_T2' if mri_review else 'CT'):
                raise ValueError('Frozen bundle modality differs from the server route.')
        else:
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            (MRIReviewBackend(model_root) if mri_review else NNUNetV2Backend(model_root))._load_contract()
        if mri_release:
            load_release_policy(mri_release_policy, model_root)
        if mri_review and not mri_release and not frozen_release and not contract.get('review_cases'):
            raise ValueError('No verified local MRI development-review scans are configured for this fold.')
        configured_error: str | None = None
    except (OSError, ValueError, RuntimeError) as exc:
        contract, configured_error = {}, str(exc)
    protocol_digest = hashlib.sha256(protocol_manifest.read_bytes()).hexdigest() if protocol_manifest.is_file() else None
    inference_lock = shared_inference_lock if shared_inference_lock is not None else Lock()
    state_lock = Lock()
    active_run: tuple[str, RunCancellation] | None = None
    app = FastAPI(title="PanSegAI MRI T2 research inference" if mri_release else "PanSegAI MRI T2 development review" if mri_review else "PanSegAI CT research demo")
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
    mount_surface_routes(app, outputs)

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

    @app.get('/surface.js', include_in_schema=False)
    def surface_javascript() -> FileResponse:
        return FileResponse(prototype / 'surface.js', media_type='text/javascript')

    @app.get('/surface.css', include_in_schema=False)
    def surface_stylesheet() -> FileResponse:
        return FileResponse(prototype / 'surface.css', media_type='text/css')

    @app.get("/healthz")
    def health() -> dict[str, object]:
        return {"ready": configured_error is None, "error": configured_error, "target_version": contract.get("target_mapping_version"), "evidence_status": "FROZEN_SINGLE_CHECKPOINT_RESEARCH_RELEASE" if frozen_release else "MRI_T2_RESEARCH_DEPLOYMENT" if mri_release else "MRI_T2_DEVELOPMENT_REVIEW_ONLY" if mri_review else "FOLD_2_MODEL; GENERAL_OR_VERIFIED_UPLOAD", "device": device, "test_time_augmentation_enabled": not disable_tta, "devices": device_options(), "default_modality": "MRI_T2" if mri_review else "CT", "development_review_only": mri_review and not mri_release and not frozen_release, "mri_research_release": mri_release or frozen_release and mri_review, "frozen_recipe": frozen_release, "binding": contract if frozen_release else None}

    app.state.readiness = health

    @app.get("/api/models")
    def models(modality: str = "CT") -> dict[str, object]:
        if frozen_release:
            return {"schema_version":1,"modality":modality,"models":frozen_catalog(contract,modality=modality,error=configured_error)+([comparator] if comparator["modality"] == modality else []),"devices":device_options(),"default_model":"nnunet"}
        try:
            catalog = model_catalog(modality=modality, interface="web",
                                    nnunet_ready=configured_error is None,
                                    nnunet_error=configured_error, contract=contract)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if mri_review:
            for record in catalog:
                record['available'] = modality == 'MRI_T2' and configured_error is None and (record['id'] == 'nnunet' or record['id'] == 'totalsegmentator' and total_adapter_ready())
                record['reason'] = ('Verified MRI T2 development review only; general uploads and release selection remain pending.'
                                    if record['available'] else configured_error or 'Not configured on this MRI development-review server.')
                if record['id'] == 'totalsegmentator' and record['available']:
                    record['reason'] = 'MRI development review: TotalSegmentator 2.18.0 total_mr, standard resolution, full scan. Weights may download on first run; pretraining overlap is unknown.'
                if record['available']:
                    record['devices'] = ('cpu', 'cuda')
                    record['binding'] = {key: contract.get(key) for key in ('fold', 'trainer', 'planned_training_epochs', 'checkpoint_final_sha256', 'target_mapping_version')}
                    if record['id'] == 'totalsegmentator':
                        record.pop('binding', None)
                    record['review_only'] = not mri_release
                    if mri_release:
                        record['research_release'] = True
                        record['reason'] = 'MRI T2 research inference. Training exposure of a general upload is unverified.'
                        if record['id']=='nnunet': record['strategies']=['single','ensemble']
        return {"schema_version": 1, "modality": modality, "models": catalog,
                "devices": device_options(), "default_model": "nnunet", "default_strategy": default_inference_strategy}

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
            data['surface_url'] = f'/api/results/{job_id}/surface'
            data['surface_download_url'] = f'/api/results/{job_id}/surface.html'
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
    def infer(case_id: str = Form(...), image: UploadFile = File(...), reference: UploadFile | None = File(None), requested_device: str | None = Form(None, alias="device"), mode: str = Form("verified"), tta: bool | None = Form(None), run_token: str | None = Form(None), model: str = Form("nnunet"), modality: str = Form("CT"), totalseg_fast: bool = Form(False), inference_strategy: str = Form("single")) -> dict[str, object]:
        nonlocal active_run
        try:
            if frozen_release:
                expected_modality = 'MRI_T2' if mri_review else 'CT'
                if modality != expected_modality or model not in {'nnunet', 'totalsegmentator'} or mode != 'general' or inference_strategy != 'single':
                    raise ValueError('Packaged inference requires the configured modality, nnU-Net or TotalSegmentator, general upload and single strategy.')
                if (model == 'nnunet' and tta is False) or totalseg_fast:
                    raise ValueError('An option conflicts with the pinned recipe: nnU-Net TTA on, standard resolution.')
                if model == 'totalsegmentator' and not comparator['available']:
                    raise ValueError(comparator['reason'])
                if model == 'totalsegmentator' and (requested_device or device) != 'cpu':
                    raise ValueError('The pinned TotalSegmentator profile requires CPU.')
                from pansegai.inference.registry import get_model
                selected_model = get_model(model, modality)
            elif mri_review:
                if modality != 'MRI_T2' or model not in {'nnunet', 'totalsegmentator'} or (mode != 'verified' and not mri_release):
                    raise ValueError('MRI development review requires a configured MRI adapter and verified development input; general inference is pending.')
                if model == 'totalsegmentator' and (not total_adapter_ready() or totalseg_fast):
                    raise ValueError('MRI comparator requires TotalSegmentator 2.18.0 and standard-resolution full-scan settings.')
                if inference_strategy not in {'single','ensemble'} or (inference_strategy=='ensemble' and (not mri_release or model!='nnunet' or mode!='general')):
                    raise ValueError('Three-fold ensemble is an MRI general research inference strategy, not held-out evaluation.')
                from pansegai.inference.registry import get_model
                selected_model = get_model(model, modality)
            else:
                selected_model = require_web_selection(model, modality)
                if inference_strategy!='single': raise ValueError('CT ensemble is not configured on this server.')
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if run_token is not None and not re.fullmatch(r"[a-f0-9-]{32,36}", run_token):
            raise HTTPException(400, "Invalid run token.")
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(409, "An inference is already running. Wait for it to finish.")
        cancellation = RunCancellation()
        with state_lock:
            active_run = (run_token or uuid4().hex, cancellation)
        destination: Path | None = None
        try:
            if (model == "nnunet" or mri_review) and configured_error is not None:
                raise HTTPException(503, f"Model configuration is invalid: {configured_error}")
            try:
                resolved_device = choose_device(requested_device if requested_device is not None else device, allow_mps=model == "nnunet" and not mri_review and not frozen_release)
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
                    if model == "totalsegmentator" and not mri_review and mode != "general":
                        raise ValueError("TotalSegmentator requires general upload mode; its pretraining exposure is unknown.")
                    if frozen_release:
                        active_contract = contract
                        if model == 'totalsegmentator':
                            active_contract = {**contract, 'target_mapping_version': 'whole_pancreas_union_reference'}
                        upload_context = {"mode":"general","modality":modality,"training_exposure":"UNVERIFIED_TRAINING_EXPOSURE","source_identity":"USER_SUPPLIED","dataset":"User-provided volume","frozen_recipe":True,"development_review_only":False}
                    elif mode == "verified":
                        validator = validate_mri_review_request if mri_review else validate_fold2_demo_request
                        verified = validator(input_path=image_path, model_root=model_root, protocol_manifest=protocol_manifest, case_id=case_id)
                        if reference_path is not None:
                            validate_fold2_demo_reference(reference_path, verified.manifest_row)
                        active_contract = verified.contract
                        upload_context = {"mode": "verified", "training_exposure": "HELD_OUT_BY_CONFIGURED_FOLD" if mri_review else "HELD_OUT_BY_FOLD_2", "dataset": "PanSegData MRI T2" if mri_review else "MSD Task07", "source_identity": "VERIFIED_DERIVED_BYTE_MATCH" if mri_review else "FROZEN_BYTE_MATCH", "fold": active_contract.get('fold'), "modality": modality, "development_review_only": mri_review and not mri_release, "mri_research_release": mri_release}
                        if mri_review:
                            if model == 'totalsegmentator':
                                upload_context['training_exposure'] = 'UNKNOWN_PRETRAINING_EXPOSURE'
                            upload_context['screening_flags'] = json.loads(verified.manifest_row.get('screening_flags', '[]'))
                            upload_context['annotation_review'] = 'Screening eligibility retained; source-target interpretation may remain unresolved.'
                    elif mode == "general":
                        active_contract = contract if model == "nnunet" else {"frozen_manifest_sha256": protocol_digest, "target_mapping": {"0": 0, "1": 1, "2": 1}, "target_mapping_version": "whole_pancreas_union_reference"}
                        if mri_release:
                            active_contract=contract
                            upload_context=classify_mri_upload(image_path,case_id=case_id,protocol_manifest=protocol_manifest,contract=contract,strategy=inference_strategy,policy_path=mri_release_policy)
                        else:
                            upload_context = classify_upload(image_path, case_id=case_id, original_filename=image.filename or "", protocol_manifest=protocol_manifest, contract=active_contract)
                        if model == "totalsegmentator":
                            upload_context["training_exposure"] = "UNKNOWN_PRETRAINING_EXPOSURE"
                    else:
                        raise ValueError("Upload mode must be general or verified.")
                    if model == 'totalsegmentator':
                        upload_context['training_exposure'] = 'UNKNOWN_PRETRAINING_EXPOSURE'
                    mapped_reference: Path | None = None
                    if reference_path is not None:
                        mapped_reference = map_reference_labels(reference_path=reference_path, image_path=image_path, target_mapping=dict(active_contract["target_mapping"]), output_path=scratch / "mapped_reference.nii.gz")
                    upload_context["reference_identity"] = ("VERIFIED_DERIVED_BYTE_MATCH" if mri_review and mode=="verified" else "FROZEN_BYTE_MATCH" if mode == "verified" else "USER_SUPPLIED_GEOMETRY_AND_LABELS_CHECKED") if reference_path is not None else "NOT_PROVIDED"
                    backend_class = FrozenBackend if frozen_release else MRIReleaseBackend if mri_release else MRIReviewBackend if mri_review else NNUNetV2Backend
                    backend = backend_class(
                        model_root,
                        **({'policy_path':mri_release_policy,'strategy':inference_strategy} if mri_release else {}),
                        demo_case_id=case_id if mode == "verified" else None,
                        preprocessing_workers=preprocessing_workers,
                        export_workers=export_workers,
                        disable_tta=not tta_enabled,
                        cancellation=cancellation,
                    )
                    if model == "totalsegmentator":
                        backend = (PackagedTotalSegmentatorBackend(comparator_root(model_root), modality, cancellation=cancellation)
                                   if frozen_release else TotalSegmentatorBackend(fast=totalseg_fast, cancellation=cancellation, **({'task': 'total_mr'} if mri_review else {})))
                    prediction = scratch / "prediction.nii.gz"
                    logging.getLogger("uvicorn.error").info("Starting inference: model=%s case=%s device=%s job=%s binding=%s", model, case_id, resolved_device, job_id, comparator["binding"] if frozen_release and model == "totalsegmentator" else active_contract)
                    cancellation.check()
                    inference_options = {'modality': 'MRI_T2'} if mri_review else {}
                    run_inference(image_path, prediction, backend=backend, device=resolved_device, **inference_options)
                    cancellation.check()
                    metadata_path = prediction.with_name("prediction.json")
                    run_metadata = json.loads(metadata_path.read_text())
                    expected_checkpoint = active_contract.get("checkpoint_final_sha256") if model == 'nnunet' and inference_strategy=="single" else None
                    if expected_checkpoint and (run_metadata.get("backend") or {}).get("checkpoint_sha256") != expected_checkpoint:
                        raise ValueError("Inference checkpoint differs from the selected registry binding. Reload the model configuration before running again.")
                    run_metadata["upload_context"] = upload_context
                    run_metadata['artifact_retention'] = {
                        'input': 'temporary upload; not retained after the request',
                        'verification': 'Use verify-run --input with the original hash-matching scan; use --prediction for a relocated downloaded mask.',
                    }
                    run_metadata.setdefault('output', {})['mask_path'] = str(destination / 'prediction.nii.gz')
                    run_metadata["model_selection"] = {"id": selected_model.id, "name": selected_model.name,
                                                       "modality": modality, "stage": selected_model.stage,
                                                       "checkpoint_sha256": active_contract.get("checkpoint_final_sha256") if model == 'nnunet' else None,
                                                       "fold": active_contract.get("fold") if model == 'nnunet' else None}
                    if frozen_release and model == 'nnunet':
                        run_metadata['model_selection'].update(inference_strategy='single',fold=contract['fold'],folds=contract['folds'],checkpoint_sha256=contract['checkpoint_final_sha256'],member_checkpoint_sha256=contract['member_checkpoint_sha256'],model_freeze_sha256=contract['model_freeze_sha256'])
                    if frozen_release and model == 'totalsegmentator':
                        run_metadata['model_selection'] = comparator['binding']
                        verify_comparator(run_metadata, comparator['binding'])
                    if mri_release and model=='nnunet':
                        run_metadata['model_selection']['inference_strategy']=inference_strategy
                        if inference_strategy=='ensemble': run_metadata['model_selection'].update(fold=None,checkpoint_sha256=None,folds=[0,1,2])
                    metadata_path.write_text(json.dumps(run_metadata, indent=2) + "\n")
                    names = {1: "whole pancreas"} if len(set(dict(active_contract["target_mapping"]).values())) == 2 else {1: "pancreas", 2: "tumour"}
                    render_demo_views(image_path=image_path, prediction_path=prediction, reference_path=mapped_reference, output_dir=destination, title=f"PanSegAI | {active_contract['target_mapping_version']} | {case_id}", target_name=str(active_contract["target_mapping_version"]), label_names=names, run_metadata_path=prediction.with_name("prediction.json"))
                    cancellation.check()
                    slice_stack = export_slice_stack(image_path, prediction, mapped_reference, destination, **({'modality': 'MRI_T2'} if mri_review else {}))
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
            response['surface_url'] = f'/api/results/{job_id}/surface'
            response['surface_download_url'] = f'/api/results/{job_id}/surface.html'
            with state_lock:
                cancellation.check()
                if (destination / 'surface3d/index.html').is_file():
                    response['surface3d'] = f'{base}/surface3d/index.html'
                    response['surface_mesh'] = f'{base}/surface3d/surface.obj'
                (destination / "response.json").write_text(json.dumps(response, indent=2) + "\n")
                active_run = None
            logging.getLogger("uvicorn.error").info("Completed inference: job=%s total_seconds=%s", job_id, response["runtime_seconds"])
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
