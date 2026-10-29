"""MRI reporting repair: explicit NON-EXECUTING Quick Save, never a GPU retry."""
from __future__ import annotations
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import build_appearance_notebooks as builder
from prepare_appearance_kaggle import configuration
from verify_appearance_saved_source import canonical_cells

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/kaggle_uploads/bounded_appearance_v1/mri"


def embedded_sources(notebook):
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.walk(ast.parse("".join(cell["source"]))):
                if (isinstance(node, ast.Assign) and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "SOURCES"):
                    return ast.literal_eval(node.value)
    raise ValueError("Missing embedded implementation")


def repair_notebook():
    notebook = builder.build("MRI", "APPEARANCE", "ONE_CASE")
    notebook["cells"].insert(0, dict(cell_type="markdown", metadata={}, id="reporting-repair-v2",
       source=["## Reporting repair — saved without execution\n",
               "Version1 completed one epoch and two inference passes, then failed with KeyError: status in final reporting.\n",
               "This repair keeps execution settings separate from the data-loader audit. Scientific settings and original evidence are unchanged.\n",
               "EXECUTE=False: Quick Save is NOT a successful rerun. Revalidate ONE_CASE and the separate capacity pilot before any guarded FULL launch.\n"]))
    if configuration(notebook) != dict(EXECUTE=False, MODALITY="MRI", EXPERIMENT_ARM="APPEARANCE", RUN_MODE="ONE_CASE", FOLD=2, SEED=20261008):
        raise ValueError("Repair must stay execution-disabled MRI ONE_CASE")
    return notebook


def main():
    prior = BASE / "appearance/one_case"
    failure = prior / "version1_failure_review"
    directory = BASE / "reporting_repair_v2"
    record = directory / "saved_operation_record.json"
    if record.exists():
        raise ValueError("Prior Quick Save intent exists: reconcile remote versions, never retry blindly")
    if json.loads((failure / "status.json").read_text()).get("status") != "ERROR" or "KeyError: 'status'" not in (failure / "execution.log").read_text():
        raise ValueError("First preserve and verify the exact original reporting failure")
    old = json.loads((failure / "saved_notebook.ipynb").read_text())
    notebook = repair_notebook()
    old_sources, new_sources = embedded_sources(old), embedded_sources(notebook)
    if set(old_sources) != set(new_sources) or [n for n in new_sources if old_sources[n] != new_sources[n]] != ["appearance_augmentation_runtime.py"]:
        raise ValueError("This repair may change only the runtime, not operators/evaluators/input helpers")
    metadata = json.loads((prior / "kernel-metadata.json").read_text())
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / metadata["code_file"]
    source.write_text(json.dumps(notebook, indent=1) + "\n")
    (directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, ApiGetKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    api = KaggleApi()
    api.authenticate()
    if api.config_values.get("username") != "haleyyt":
        raise ValueError("Repair is scoped to the original haleyyt MRI notebook")
    get = ApiGetKernelRequest()
    get.user_name, get.kernel_slug = metadata["id"].split("/")
    with api.build_kaggle_client() as client:
        remote = client.kernels.kernels_api_client.get_kernel(get)
    if remote.metadata.current_version_number != 1 or canonical_cells(json.loads(remote.blob.source)) != canonical_cells(old):
        raise ValueError("Remote notebook changed: reconcile before saving over any newer work")
    if api.kernels_status(metadata["id"]).status.name != "ERROR":
        raise ValueError("Original failed run must be terminal; do not modify a healthy job")
    intent = dict(status="QUICK_SAVE_INTENT_RECORDED", utc=datetime.now(timezone.utc).isoformat(),
                  kernel=metadata["id"], operation="QUICK_SAVE", training_requested=False,
                  full_training_requested=False, configuration=configuration(notebook),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  repaired_issue="Execution settings were overwritten by dataloader audit before final status serialization",
                  prior_failed_version=1, original_evidence_preserved=True,
                  scientific_sources_unchanged=sorted(n for n in new_sources if n != "appearance_augmentation_runtime.py"))
    record.write_text(json.dumps(intent, indent=2) + "\n")
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = metadata["id"], metadata["title"]
    request.text = json.dumps(notebook)
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_gpu, request.enable_tpu, request.enable_internet = True, True, False, True
    request.machine_shape, request.docker_image = metadata["machine_shape"], metadata["docker_image"]
    request.session_timeout_seconds = 7200
    request.dataset_data_sources, request.kernel_data_sources = metadata["dataset_sources"], metadata["kernel_sources"]
    request.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.save_kernel(request)
    intent.update(status="QUICK_SAVE_RESPONSE_REQUIRES_SOURCE_VERIFICATION", response=response.to_dict(ignore_defaults=False))
    record.write_text(json.dumps(intent, indent=2) + "\n")
    print(json.dumps(intent, indent=2))
    if response.error or response.invalid_dataset_sources or response.invalid_kernel_sources:
        raise RuntimeError("Quick Save rejected; preserve intent and diagnose without blind retries")


if __name__ == "__main__":
    main()
