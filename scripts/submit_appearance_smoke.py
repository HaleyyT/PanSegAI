"""Submit exactly one authorised smoke via the official client, with intent guard.

No FULL mode, retry loop, sharing change, cancellation or other-fold support.
Any ambiguous response leaves an intent that blocks another submission.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from prepare_appearance_kaggle import configuration


def normalized_quota(quota, account):
    """Use total_seconds: SDK 2.2.4's JSON serializer discards timedelta days."""
    gpu = quota.gpu_quota
    return dict(source="official_kaggle_quota", account=account, checked_at_utc=datetime.now(timezone.utc).isoformat(),
                total_gpu_hours=gpu.total_time_allowed.total_seconds() / 3600,
                used_gpu_hours=gpu.time_used.total_seconds() / 3600,
                remaining_gpu_hours=(gpu.total_time_allowed - gpu.time_used).total_seconds() / 3600,
                reserved_active_gpu_hours=gpu.time_reserved.total_seconds() / 3600,
                refresh_at_utc=quota.quota_refresh_time.isoformat(),
                conversion="timedelta.total_seconds; do not use SDK JSON duration serializer")


def main(directory):
    directory = Path(directory)
    record = directory / "saved_operation_record.json"
    if record.exists():
        raise ValueError("Prior intent exists: inspect saved versions, never blindly submit twice")
    meta = json.loads((directory / "kernel-metadata.json").read_text())
    source = directory / meta["code_file"]
    notebook = json.loads(source.read_text())
    config = configuration(notebook)
    if (config.get("EXECUTE") is not True or config.get("RUN_MODE") not in ("ONE_CASE", "SMOKE")
            or config.get("EXPERIMENT_ARM") not in ("CONTROL", "APPEARANCE")
            or config.get("FOLD") != 2 or config.get("SEED") != 20261008 or not meta["is_private"]):
        raise ValueError("Not an authorised technical smoke scope")
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    api = KaggleApi()
    api.authenticate()
    account = api.config_values.get("username")
    if account != "haleyyt" or meta["id"].split("/")[0] != account:
        raise ValueError("Official authenticated account must match browser-confirmed haleyyt")
    quota = api.quota_view()
    gpu = quota.gpu_quota
    if gpu is None or any(v is None for v in (gpu.total_time_allowed, gpu.time_used, gpu.time_reserved)):
        raise ValueError("Official quota and active reservations are unverifiable")
    free_hours = (gpu.total_time_allowed - gpu.time_used - gpu.time_reserved).total_seconds() / 3600
    # Reserve the declared two-hour maximum on T4x2 plus headroom, not a billing claim.
    if free_hours < 6:
        raise ValueError(f"Insufficient conservative smoke allowance after reservations: {free_hours:.2f} hours")
    existing = {item.ref: item for item in api.kernels_list(mine=True, search="PanSegAI", page_size=100)}
    if meta["id"] in existing:
        state = api.kernels_status(meta["id"]).status.name
        if state not in ("COMPLETE", "ERROR", "CANCELLED", "CANCELED"):
            raise ValueError("An existing run is not terminal; never interrupt or duplicate it")
        if config["RUN_MODE"] == "ONE_CASE":
            raise ValueError("Existing notebook must be reconciled before its first one-case submission")
    intent = dict(status="INTENT_RECORDED_NOT_YET_CONFIRMED", utc=datetime.now(timezone.utc).isoformat(),
                  kernel=meta["id"], configuration=config, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  operation="SAVE_AND_RUN_ALL", training_requested=True, full_training_requested=False,
                  quota_snapshot=normalized_quota(quota, account), smoke_allowance_available_hours=free_hours)
    record.write_text(json.dumps(intent, indent=2) + "\n")
    # Explicit saved-run type: kernels push is NOT used as an implicit default.
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = meta["id"], meta["title"]
    request.text = json.dumps(notebook)
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_gpu, request.enable_tpu, request.enable_internet = True, True, False, True
    request.machine_shape, request.docker_image = meta["machine_shape"], meta["docker_image"]
    request.session_timeout_seconds = 7200
    request.dataset_data_sources, request.kernel_data_sources = meta["dataset_sources"], meta["kernel_sources"]
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.save_kernel(request)
    intent.update(status="SAVE_RESPONSE_RECEIVED_REQUIRES_REMOTE_VERIFICATION", response=response.to_dict(ignore_defaults=False))
    record.write_text(json.dumps(intent, indent=2) + "\n")
    print(json.dumps(intent, indent=2))
    if response.error or response.invalid_dataset_sources or response.invalid_kernel_sources:
        raise RuntimeError("Kaggle rejected this save; preserve record and diagnose, do not blindly retry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    main(parser.parse_args().directory)
