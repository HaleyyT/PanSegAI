"""Stage the authorised technical smoke without changing disabled originals."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import build_appearance_notebooks as builder

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"


def configuration(notebook):
    result = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in ("EXECUTE", "MODALITY", "EXPERIMENT_ARM", "RUN_MODE", "FOLD", "SEED"):
                    if name in result:
                        raise ValueError("Duplicate top-level configuration")
                    result[name] = ast.literal_eval(node.value)
    return result


def activated_notebook(modality, mode, arm):
    if mode not in ("ONE_CASE", "SMOKE") or arm not in ("CONTROL", "APPEARANCE"):
        raise ValueError("This staging entry point cannot enable FULL")
    notebook = builder.build(modality, arm, mode)
    changed = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and cell["source"].count("EXECUTE = False\n") == 1:
            cell["source"][cell["source"].index("EXECUTE = False\n")] = "EXECUTE = True\n"
            changed += 1
    if changed != 1:
        raise ValueError("Expected exactly one execution gate")
    expected = dict(EXECUTE=True, MODALITY=modality, EXPERIMENT_ARM=arm, RUN_MODE=mode, FOLD=2, SEED=20261008)
    if configuration(notebook) != expected:
        raise ValueError("Staged scope mismatch")
    notebook["cells"].insert(0, dict(cell_type="markdown", metadata={}, id="authorised-saved-smoke",
       source=[f"## Authorised saved execution: {modality} {arm} {mode}\n",
               "`EXECUTE=True` in this staged copy. ONE_CASE means one epoch and one held-out final export, inferred twice; NOT 100 epochs.\n",
               "The original repository notebooks remain execution-disabled. A one-case PASS cannot approve FULL.\n"]))
    return notebook


def stage(modality, mode="ONE_CASE", arm="APPEARANCE", account="haleyyt"):
    if account != "haleyyt":
        raise ValueError("Current authorisation/account was verified as haleyyt")
    path = ROOT / "data/kaggle_uploads/bounded_appearance_v1" / modality.lower() / arm.lower() / mode.lower()
    if (path / "saved_operation_record.json").exists():
        raise ValueError("Existing operation intent: inspect remote versions before any resubmission")
    notebook = activated_notebook(modality, mode, arm)
    name = builder.NAMES[modality]
    metadata = dict(id=f"{account}/pansegai-{modality.lower()}-bounded-appearance-fold-2",
                    title=f"PanSegAI {modality} Bounded Appearance Fold 2", code_file=name,
                    language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=True, enable_tpu=False, enable_internet=True,
                    machine_shape="NvidiaTeslaT4", docker_image=IMAGE,
                    dataset_sources=(["haleyyt/nnu-net-msd-task07-merged-preprocessing-output", "haleyyt/haleyyt"] if modality == "CT" else
                                     ["haleyyt/pansegai-mri-t2-frozen-protocol-v1", "haleyyt/pansegai-mri-t2-workflow-code-v2"]),
                    kernel_sources=[] if modality == "CT" else ["haleyyt/pansegai-mri-t2-protocol-preprocessing"],
                    competition_sources=[], model_sources=[])
    path.mkdir(parents=True, exist_ok=True)
    (path / name).write_text(json.dumps(notebook, indent=1) + "\n")
    (path / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (path / "staging_manifest.json").write_text(json.dumps(dict(configuration=configuration(notebook),
                  source_sha256=hashlib.sha256((path / name).read_bytes()).hexdigest(),
                  training_requested=True, full_training_requested=False), indent=2) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=["CT", "MRI"], required=True)
    parser.add_argument("--mode", choices=["ONE_CASE", "SMOKE"], default="ONE_CASE")
    parser.add_argument("--arm", choices=["CONTROL", "APPEARANCE"], default="APPEARANCE")
    args = parser.parse_args()
    print(stage(args.modality, args.mode, args.arm))
