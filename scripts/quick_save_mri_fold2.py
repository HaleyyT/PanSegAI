"""Save the verified full fold-2 notebook without launching GPU training.

Run with the authenticated Kaggle CLI Python environment. QUICK_SAVE is an
official SDK execution type; the ordinary CLI push defaults to executing.
Never print authentication headers or make private inputs public.
"""
import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/kaggle_uploads/mri_fold_submission/fold2/full"
metadata = json.loads((FOLDER / "kernel-metadata.json").read_text())
notebook = json.loads((FOLDER / metadata["code_file"]).read_text())
config = {}
source = notebook["cells"][1]["source"]
exec("".join(source) if isinstance(source, list) else source, config)
assert config["RUN_MODE"] == "FULL" and config["FOLD_TO_TRAIN"] == 2
assert config["SMOKE_APPROVAL"]["fold"] == 2
assert config["SMOKE_APPROVAL"]["status"] == "SMOKE_TRAINING_AND_ONE_CASE_VALIDATION_COMPLETE"
assert metadata["id"] == "haleyyt/pansegai-mri-t2-fold-2-training"
assert metadata["is_private"] is True
for cell in notebook["cells"]:
    if isinstance(cell["source"], list):
        cell["source"] = "".join(cell["source"])
    if cell["cell_type"] == "code":
        compile(cell["source"], cell["id"], "exec")
        cell["outputs"] = []
        cell["execution_count"] = None

request = ApiSaveKernelRequest()
request.slug = metadata["id"]
request.new_title = metadata["title"]
request.text = json.dumps(notebook)
request.language = "python"
request.kernel_type = "notebook"
request.is_private = True
request.enable_gpu = True
request.enable_tpu = False
request.enable_internet = True
request.machine_shape = "NvidiaTeslaT4"
request.dataset_data_sources = metadata["dataset_sources"]
request.kernel_data_sources = metadata["kernel_sources"]
request.kernel_execution_type = KernelExecutionType.QUICK_SAVE
# Overall ceiling; the worker separately caps training/validation at 8.5 h.
request.session_timeout_seconds = 36000
api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as client:
    response = client.kernels.kernels_api_client.save_kernel(request)
    print("Quick Save response:", response)
