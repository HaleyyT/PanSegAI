"""Official Kaggle saved-run smoke, or NON-EXECUTING FULL Quick Save.

Each operation writes intent before the network call. A prior intent blocks
blind retries: inspect Kaggle versions after ambiguous responses instead.
FULL always uses QUICK_SAVE, never SAVE_AND_RUN_ALL.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/kaggle_uploads/mri_z_acquisition/fold2/control"


def main(mode):
    directory = BASE / mode.lower()
    metadata = json.loads((directory / "kernel-metadata.json").read_text())
    source = directory / metadata["code_file"]
    notebook = json.loads(source.read_text())
    # Read literal configuration, not an arbitrary substring in embedded code.
    config = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["source"] = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            tree = ast.parse(cell["source"])
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    if node.targets[0].id in ("RUN_MODE", "EXPERIMENT_ARM", "FOLD_TO_TRAIN", "TRAINING_SEED"):
                        config[node.targets[0].id] = ast.literal_eval(node.value)
            cell["outputs"], cell["execution_count"] = [], None
    assert config == dict(RUN_MODE=mode, EXPERIMENT_ARM="CONTROL", FOLD_TO_TRAIN=2, TRAINING_SEED=20261008)
    record = directory / "saved_operation_record.json"
    if record.exists():
        raise ValueError("Prior operation intent exists: inspect saved versions, do not submit twice")
    if mode == "FULL":
        review = json.loads((BASE / "independent_smoke_review/independent_verification.json").read_text())
        if review["status"] != "INDEPENDENT_MRI_Z_EXECUTION_REVIEW_PASS" or review["arm"] != "CONTROL" or not review["capacity"]["full_runtime_gate_pass"]:
            raise ValueError("Missing independently verified CONTROL smoke/capacity")
    kind = KernelExecutionType.SAVE_AND_RUN_ALL if mode == "SMOKE" else KernelExecutionType.QUICK_SAVE
    intent = dict(mode=mode, arm="CONTROL", kernel=metadata["id"],
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  operation=kind.name, training_requested=mode == "SMOKE",
                  status="INTENT_RECORDED_NOT_YET_CONFIRMED", utc=datetime.now(timezone.utc).isoformat())
    record.write_text(json.dumps(intent, indent=2) + "\n")
    api = KaggleApi()
    api.authenticate()
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = metadata["id"], metadata["title"]
    request.text = json.dumps(notebook)
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_gpu, request.enable_tpu = True, True, False
    request.enable_internet = True
    request.machine_shape, request.docker_image = metadata["machine_shape"], metadata["docker_image"]
    request.session_timeout_seconds = 7200 if mode == "SMOKE" else 36000
    request.dataset_data_sources, request.kernel_data_sources = metadata["dataset_sources"], metadata["kernel_sources"]
    request.kernel_execution_type = kind
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.save_kernel(request)
    intent.update(version_number=response.version_number, kernel_id=response.kernel_id,
                  url=response.url, error=response.error,
                  invalid_dataset_sources=response.invalid_dataset_sources,
                  invalid_kernel_sources=response.invalid_kernel_sources,
                  status="SAVE_RESPONSE_RECEIVED_REQUIRES_REMOTE_SOURCE_VERIFICATION")
    record.write_text(json.dumps(intent, indent=2) + "\n")
    print(json.dumps(intent, indent=2))
    if intent["error"] or intent["invalid_dataset_sources"] or intent["invalid_kernel_sources"]:
        raise RuntimeError("Save rejected; preserve record and do not resubmit blindly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["SMOKE", "FULL"], required=True)
    main(parser.parse_args().mode)
