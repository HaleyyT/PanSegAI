"""One HUMAN-AUTHORISED rerun of the exact disabled MRI repair, never FULL.

The old generic smoke helper deliberately refuses blind ONE_CASE resubmission.
This narrow entry point instead reconciles the exact reviewed Quick Save and
records a fresh intent before submitting a single new saved run.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from prepare_appearance_kaggle import configuration
from quicksave_mri_appearance_repair import embedded_sources
from submit_appearance_smoke import normalized_quota
from verify_appearance_saved_source import canonical_cells

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/kaggle_uploads/bounded_appearance_v1/mri"


def activate_reviewed_repair(notebook):
    expected = dict(EXECUTE=False, MODALITY="MRI", EXPERIMENT_ARM="APPEARANCE", RUN_MODE="ONE_CASE", FOLD=2, SEED=20261008)
    if configuration(notebook) != expected:
        raise ValueError("Only the reviewed, disabled MRI ONE_CASE repair can be activated")
    result = deepcopy(notebook)
    changed = 0
    for cell in result["cells"]:
        if cell["cell_type"] == "code":
            lines = "".join(cell["source"]).splitlines(True)
            if "EXECUTE = False\n" in lines:
                lines[lines.index("EXECUTE = False\n")] = "EXECUTE = True\n"
                cell["source"] = lines
                changed += 1
    if changed != 1 or embedded_sources(result) != embedded_sources(notebook):
        raise ValueError("Rerun may enable execution only, not change the reviewed implementation")
    # Revise the non-executing Quick Save banner; all scientific code is retained.
    if result["cells"][0].get("id") != "reporting-repair-v2":
        raise ValueError("Unexpected predecessor notebook")
    result["cells"][0] = dict(cell_type="markdown", metadata={}, id="authorised-repaired-one-case-rerun",
       source=["## Explicitly authorised MRI repair smoke rerun\n",
               "Version1 failed in final reporting; Version2 saved the repair without execution. The human now authorised this one saved rerun.\n",
               "EXECUTE=True; ONE_CASE; one epoch on the unchanged training pool and one held-out case inferred twice. No CT or FULL run.\n",
               "A technical PASS is not model improvement or capacity approval; the separate five-epoch pilot remains required before FULL.\n"])
    if configuration(result) != dict(expected, EXECUTE=True):
        raise ValueError("Unexpected activated scope")
    return result


def main():
    predecessor = BASE / "reporting_repair_v2"
    previous = json.loads((predecessor / "saved_operation_record.json").read_text())
    directory = BASE / "appearance/one_case_repaired_v3"
    record = directory / "saved_operation_record.json"
    if record.exists():
        raise ValueError("Prior rerun intent exists: reconcile saved versions, never submit twice")
    if (previous.get("operation") != "QUICK_SAVE" or previous.get("training_requested") is not False
            or previous.get("response", {}).get("versionNumber") != 2
            or previous.get("cells_match") is not True or previous.get("private_inputs_match") is not True):
        raise ValueError("The exact predecessor Quick Save must first be verified")
    metadata = json.loads((predecessor / "kernel-metadata.json").read_text())
    disabled = json.loads((predecessor / metadata["code_file"]).read_text())
    notebook = activate_reviewed_repair(disabled)
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    api = KaggleApi()
    api.authenticate()
    if api.config_values.get("username") != "haleyyt" or metadata["id"] != "haleyyt/pansegai-mri-bounded-appearance-fold-2":
        raise ValueError("Rerun is scoped to the original haleyyt MRI notebook only")
    get = ApiGetKernelRequest()
    get.user_name, get.kernel_slug = metadata["id"].split("/")
    with api.build_kaggle_client() as client:
        current = client.kernels.kernels_api_client.get_kernel(get)
    if current.metadata.current_version_number != 2 or canonical_cells(json.loads(current.blob.source)) != canonical_cells(disabled):
        raise ValueError("Remote source/version changed; reconcile before rerunning")
    if api.kernels_status(metadata["id"]).status.name != "COMPLETE":
        raise ValueError("Expected terminal non-executing Quick Save; do not duplicate or modify an active job")
    quota = api.quota_view()
    gpu = quota.gpu_quota
    if gpu is None or any(v is None for v in (gpu.total_time_allowed, gpu.time_used, gpu.time_reserved)):
        raise ValueError("Unverifiable quota or active allocations")
    free = (gpu.total_time_allowed - gpu.time_used - gpu.time_reserved).total_seconds() / 3600
    if free < 6:
        raise ValueError("Insufficient conservative smoke allowance after active reservations")
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / metadata["code_file"]
    source.write_text(json.dumps(notebook, indent=1) + "\n")
    (directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    intent = dict(status="AUTHORISED_REPAIRED_SMOKE_INTENT_RECORDED", utc=datetime.now(timezone.utc).isoformat(),
                  kernel=metadata["id"], predecessor_version=2, failed_historical_version=1,
                  configuration=configuration(notebook), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  reviewed_implementation_unchanged=True, operation="SAVE_AND_RUN_ALL", training_requested=True,
                  full_training_requested=False, quota_snapshot=normalized_quota(quota, "haleyyt"),
                  human_authorisation="Rerun the repaired MRI smoke once and set interval status watching; no CT or FULL launch")
    record.write_text(json.dumps(intent, indent=2) + "\n")
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = metadata["id"], metadata["title"]
    request.text = json.dumps(notebook)
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_gpu, request.enable_tpu, request.enable_internet = True, True, False, True
    request.machine_shape, request.docker_image = metadata["machine_shape"], metadata["docker_image"]
    request.session_timeout_seconds = 7200
    request.dataset_data_sources, request.kernel_data_sources = metadata["dataset_sources"], metadata["kernel_sources"]
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.save_kernel(request)
    intent.update(status="SAVE_RESPONSE_RECEIVED_REQUIRES_REMOTE_VERIFICATION", response=response.to_dict(ignore_defaults=False))
    record.write_text(json.dumps(intent, indent=2) + "\n")
    print(json.dumps(intent, indent=2))
    if response.error or response.invalid_dataset_sources or response.invalid_kernel_sources:
        raise RuntimeError("Rerun save rejected: preserve intent and diagnose without blind retries")


if __name__ == "__main__":
    main()
