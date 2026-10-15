"""Quick-save the staged CT FULL notebook using Kaggle's official SDK.

This is explicitly QUICK_SAVE, never SAVE_AND_RUN_ALL. It allocates no training
session. The source and exact required private inputs are fixed to the reviewed
handover; no sharing permission changes occur in this script.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data/kaggle_uploads/ct_sampling_e2/fold2/capacity_v2/full_budget11"
SOURCE = STAGE / "05-03_ct_foreground_sampling_fold2_full_budget11_v1.ipynb"
EXPECTED_SHA256 = "50f66efc99fa290a9a6475215a68a53ac412e4e1bab97d9379396735ec336820"


def main():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Staged FULL notebook changed; review before Quick Save")
    notebook = json.loads(SOURCE.read_text())
    for cell in notebook["cells"]:
        if isinstance(cell["source"], list):
            cell["source"] = "".join(cell["source"])
        if cell["cell_type"] == "code":
            compile(cell["source"], "quicksave-reviewed-full", "exec")
            cell["outputs"] = []
            cell["execution_count"] = None
    metadata = json.loads((STAGE / "kernel-metadata.json").read_text())
    api = KaggleApi()
    api.authenticate()  # Use existing official configuration; never print secrets.
    request = ApiSaveKernelRequest()
    request.id = 138079425
    request.slug = metadata["id"]
    request.new_title = metadata["title"]
    request.text = json.dumps(notebook)
    request.language = "python"
    request.kernel_type = "notebook"
    request.is_private = True
    request.enable_gpu = True  # Saved setting only; QUICK_SAVE does not train.
    request.enable_tpu = False
    request.enable_internet = True
    request.machine_shape = "NvidiaTeslaT4"
    request.session_timeout_seconds = 39600
    request.dataset_data_sources = metadata["dataset_sources"]
    request.kernel_data_sources = metadata["kernel_sources"]
    request.competition_data_sources = []
    request.model_data_sources = []
    # Keep the exact official image used by the successful Version 3 pilot.
    saved_metadata = json.loads((STAGE.parent / "remote_completed_version3/kernel-metadata.json").read_text())
    request.docker_image = saved_metadata["docker_image"]
    request.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    assert request.kernel_execution_type is KernelExecutionType.QUICK_SAVE
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.save_kernel(request)
    result = dict(version_number=response.version_number, kernel_id=response.kernel_id,
                  url=response.url, error=response.error,
                  invalid_dataset_sources=response.invalid_dataset_sources,
                  invalid_kernel_sources=response.invalid_kernel_sources,
                  requested_execution_type="QUICK_SAVE", training_requested=False,
                  source_notebook_sha256=EXPECTED_SHA256,
                  readable_submission_helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print(json.dumps(result, indent=2))
    if result["error"] or result["invalid_dataset_sources"] or result["invalid_kernel_sources"]:
        raise RuntimeError("Quick Save rejected; do not report saved or retry blindly")


if __name__ == "__main__":
    main()
