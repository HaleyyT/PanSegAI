"""Stage ONLY the new sequential CT technical pilot; no remote actions."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import build_ct_appearance_staged_notebooks as builder
from prepare_appearance_kaggle import IMAGE, configuration

ROOT = Path(__file__).resolve().parents[1]
TARGET = "haleyyt/pansegai-ct-appearance-staged-training-fold-2"


def stage():
    directory = ROOT / "data/kaggle_uploads/bounded_appearance_v1/ct/appearance/staged_v1/pilot"
    if directory.exists():
        raise ValueError("Prior staging exists; reconcile before reuse, never blindly retry")
    notebook = builder.build("PILOT_CHAIN")
    changed = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and "EXECUTE = False\n" in cell["source"]:
            cell["source"][cell["source"].index("EXECUTE = False\n")] = "EXECUTE = True\n"
            changed += 1
    if changed != 1:
        raise ValueError("Expected a single execution gate")
    notebook["cells"].insert(0, dict(cell_type="markdown", metadata={}, id="authorised-ct-transfer-pilot",
        source=["## Authorised CT checkpoint-transfer technical pilot — NOT FULL\n",
                "Five fresh epochs on all149 training/all74 online-validation cases; three geometry-selected final cases inferred twice from the reloaded checkpoint.\n",
                "No FULL launch, CONTROL, retry, or MRI modification is performed by this notebook.\n"]))
    name = builder.NAMES["PILOT_CHAIN"]
    meta = dict(id=TARGET, title="PanSegAI CT Appearance Staged Training Fold 2", code_file=name,
                language="python", kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False,
                enable_internet=True, machine_shape="NvidiaTeslaT4", docker_image=IMAGE,
                dataset_sources=["haleyyt/nnu-net-msd-task07-merged-preprocessing-output", "haleyyt/haleyyt"],
                kernel_sources=[], competition_sources=[], model_sources=[])
    directory.mkdir(parents=True)
    source = json.dumps(notebook, indent=1) + "\n"
    (directory / name).write_text(source)
    (directory / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (directory / "staging_manifest.json").write_text(json.dumps(dict(configuration=configuration(notebook),
                  stage="PILOT_CHAIN", source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  training_requested=True, full_training_requested=False,
                  human_authorisation="19 October: check technical readiness and run both full-development notebooks if feasible; new checkpoint-transfer pilot is the prerequisite, not a FULL admission."), indent=2) + "\n")
    return directory


if __name__ == "__main__":
    print(stage())
