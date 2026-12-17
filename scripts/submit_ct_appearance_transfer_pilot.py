"""Submit one CT transfer pilot with official SDK and an atomic no-retry intent.

Cannot submit FULL, change sharing, modify MRI or replace the original CT smoke.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from prepare_appearance_kaggle import configuration, IMAGE
from prepare_ct_appearance_transfer_pilot import TARGET
from submit_appearance_smoke import normalized_quota


def main(directory):
    directory = Path(directory)
    record_path = directory / "saved_operation_record.json"
    if record_path.exists():
        raise ValueError("Prior intent blocks another attempt; reconcile saved source/version, never retry blindly")
    meta = json.loads((directory / "kernel-metadata.json").read_text())
    source = directory / meta["code_file"]
    notebook = json.loads(source.read_text())
    config = configuration(notebook)
    stages = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "STAGE" for t in node.targets):
                    stages.append(ast.literal_eval(node.value))
    if (config != dict(EXECUTE=True, MODALITY="CT", EXPERIMENT_ARM="APPEARANCE", RUN_MODE="PILOT", FOLD=2, SEED=20261008)
            or stages != ["PILOT_CHAIN"] or meta["id"] != TARGET or meta["docker_image"] != IMAGE
            or meta["machine_shape"] != "NvidiaTeslaT4" or not meta["is_private"] or meta["kernel_sources"]
            or set(meta["dataset_sources"]) != {"haleyyt/nnu-net-msd-task07-merged-preprocessing-output", "haleyyt/haleyyt"}):
        raise ValueError("Not the exact authorised private CT transfer pilot")
    manifest = json.loads((directory / "staging_manifest.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["source_sha256"]:
        raise ValueError("Staged notebook changed")
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest, ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType, KernelsListViewType, KernelsListSortType
    api = KaggleApi(); api.authenticate()
    if api.config_values.get("username") != "haleyyt":
        raise ValueError("Wrong authenticated account")
    refs, token = set(), None
    for page in range(1, 10):
        req = ApiListKernelsRequest(); api._set_paging(req, 100, token, page)
        req.group, req.user, req.sort_by = KernelsListViewType.PUBLIC_AND_USERS_PRIVATE, "haleyyt", KernelsListSortType.DATE_RUN
        req.language = req.kernel_type = req.output_type = "all"
        with api.build_kaggle_client() as client:
            response = client.kernels.kernels_api_client.list_kernels(req)
        refs.update(k.ref for k in response.kernels or [])
        token = response.next_page_token
        if not token:
            break
    else:
        raise ValueError("Private notebook listing incomplete")
    if TARGET in refs or "haleyyt/pansegai-ct-appearance-staged-evaluation-fold-2" in refs:
        raise ValueError("Staged notebook already exists: reconcile before any save")
    quota = normalized_quota(api.quota_view(), "haleyyt")
    allocation = json.loads((directory / "active_allocation_review.json").read_text())
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(allocation["checked_at_utc"])).total_seconds()
    if (not 0 <= age <= 3600 or allocation.get("observed_active_notebooks") != ["haleyyt/pansegai-mri-bounded-appearance-fold-2"]
            or allocation.get("authenticated_ui_active_count") != 1):
        raise ValueError("Fresh active-allocation review required")
    mri_state = api.kernels_status("haleyyt/pansegai-mri-bounded-appearance-fold-2").status.name
    # Cover MRI's remaining declared session limit, not its entire elapsed run.
    started = datetime.fromisoformat("2026-10-19T05:25:26.134658+00:00")
    elapsed = (datetime.now(timezone.utc) - started).total_seconds() / 3600
    mri_reserved = max(0., 10 - elapsed) + .25 if mri_state in ("RUNNING", "QUEUED", "PENDING") else 0.
    # Two-hour pilot cap, preliminary BOTH CT stages, and two-hour headroom.
    required = max(mri_reserved, quota["reserved_active_gpu_hours"]) + 2 + 12.5 + 2
    if quota["remaining_gpu_hours"] < required:
        raise ValueError(f"Insufficient allowance to check handover and retain planned FULL stages: need{required:.2f}h")
    record = dict(status="INTENT_RECORDED_NOT_YET_CONFIRMED", utc=datetime.now(timezone.utc).isoformat(),
                  kernel=TARGET, configuration=config, stage="PILOT_CHAIN", operation="SAVE_AND_RUN_ALL",
                  training_requested=True, full_training_requested=False, source_sha256=manifest["source_sha256"],
                  quota_snapshot=quota, active_allocation_review=allocation, mri_status=mri_state,
                  required_session_hour_allowance=required, mri_remaining_session_reservation=mri_reserved,
                  human_authorisation=manifest["human_authorisation"])
    with record_path.open("x") as stream:
        json.dump(record, stream, indent=2)
    request = ApiSaveKernelRequest()
    request.slug, request.new_title, request.text = TARGET, meta["title"], json.dumps(notebook)
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_gpu, request.enable_tpu, request.enable_internet = True, True, False, True
    request.machine_shape, request.docker_image = meta["machine_shape"], meta["docker_image"]
    request.session_timeout_seconds = 7200
    request.dataset_data_sources, request.kernel_data_sources = meta["dataset_sources"], []
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.save_kernel(request)
    record.update(status="SAVE_RESPONSE_RECEIVED_REQUIRES_REMOTE_VERIFICATION", response=response.to_dict(ignore_defaults=False))
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    if response.error or response.invalid_dataset_sources or response.invalid_kernel_sources:
        raise RuntimeError("Save rejected/ambiguous; preserve intent and diagnose, never blindly retry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    main(parser.parse_args().directory)
