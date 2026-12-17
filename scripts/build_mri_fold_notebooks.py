"""Build standalone Kaggle fold notebooks, embedding the reviewed worker.

Use notebook output as a native input: no download/re-upload or new dataset is
required. Formal and smoke outputs are separate and never resumed across modes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(fold, mode="SMOKE", smoke_contract=None):
    original = json.loads((ROOT / f"notebooks/04-0{4+fold}_mri_protocol_train_fold{fold}_v1.ipynb").read_text())
    worker = (ROOT / "scripts/run_mri_fold_training.py").read_text()
    config = f'''# 1. Run configuration: SMOKE first, then FULL after inspecting its outputs.
RUN_MODE = {mode!r}  # "SMOKE" or "FULL"
FOLD_TO_TRAIN = {fold}
assert RUN_MODE in {{"SMOKE", "FULL"}}
'''
    approval = None
    if smoke_contract:
        approval = json.loads(Path(smoke_contract).read_text())
        if (approval.get("status") != "SMOKE_TRAINING_AND_ONE_CASE_VALIDATION_COMPLETE"
                or approval.get("fold") != fold or approval.get("epochs") != 2
                or approval.get("nnUNet_compile") is not True
                or len(approval.get("validated_case_ids", [])) != 1
                or not math.isfinite(approval.get("projected_full_seconds_conservative", float("inf")))
                or approval.get("projected_full_seconds_conservative", float("inf")) > 36000):
            raise ValueError("Smoke evidence is not a successful compiled pilot within the 10-hour target")
    if mode == "FULL" and approval is None:
        raise ValueError("FULL submission requires --smoke-contract from this fold's passing compiled pilot")
    config += f"SMOKE_APPROVAL = {approval!r}\n"
    config += "if RUN_MODE == 'FULL':\n    assert SMOKE_APPROVAL is not None, 'Inspect this fold smoke, then build FULL with --smoke-contract'\n"
    original["cells"][1]["source"] = [s.replace("check=True)", "check=True, timeout=600)") for s in original["cells"][1]["source"]]
    cells = [
        {"cell_type": "markdown", "source": [f"# PanSegAI MRI T2 — fold {fold}: smoke / 100-epoch training\n\n",
        "Attach the full MRI preprocessing notebook output, the same frozen MRI protocol and workflow code v2. "
        "Do NOT attach CT preprocessing, TotalSegmentator predictions, or the one-case preprocessing smoke output.\n\n"
        "SMOKE: two standard training epochs on this fold's training set, followed by ONE held-out case prediction. "
        "This tests training, inference/export and steady-state timing after compilation warm-up; Dice is not a quality criterion. "
        "FULL: a fresh official nnUNetTrainer_100epochs run, then ALL 100 held-out validation cases. "
        "Never reuse the smoke checkpoint for formal training. Three folds each use 200 training / 100 validation cases.\n\n"
        "Enable CUDA GPU and Internet. Only one GPU is used. Runtime is measured, not guaranteed: "
        "use smoke timings before scheduling full runs; the training stage has an 8.5-hour safety budget. "
        "Logs/checkpoints remain evidence if a genuine integrity, memory or runtime failure occurs.\n"], "metadata": {}},
        {"cell_type": "code", "source": config.splitlines(True), "metadata": {}},
        original["cells"][1], original["cells"][2],
        {"cell_type": "code", "metadata": {}, "source": [
            "# 4. Run the embedded, hash-bound worker in a fresh process.\n",
            f"WORKER_SOURCE = {worker!r}\n",
            f"assert hashlib.sha256(WORKER_SOURCE.encode()).hexdigest() == {hashlib.sha256(worker.encode()).hexdigest()!r}\n",
            "worker_path = Path('/kaggle/working/run_mri_fold_training.py')\n",
            "worker_path.write_text(WORKER_SOURCE)\n",
            "import os\n",
            "env = dict(os.environ, PYTHONPATH=str(CODE_ROOT / 'scripts') + os.pathsep + str(CODE_ROOT / 'src'))\n",
            "OUTPUT_ROOT = Path(f'/kaggle/working/mri_{RUN_MODE.lower()}_fold{FOLD_TO_TRAIN}_v2')\n",
            "command = [sys.executable, '-u', str(worker_path), '--fold', str(FOLD_TO_TRAIN), '--mode', RUN_MODE, '--output-root', str(OUTPUT_ROOT)]\n",
            "if RUN_MODE == 'FULL':\n",
            "    approval_path = Path('/kaggle/working/reviewed_smoke_contract.json')\n",
            "    approval_path.write_text(json.dumps(SMOKE_APPROVAL, indent=2))\n",
            "    command += ['--smoke-approval', str(approval_path)]\n",
            "subprocess.run(command, env=env, check=True)\n"]},
        {"cell_type": "code", "metadata": {}, "source": [
            "# 5. Verify completion evidence, never just a notebook green tick.\n",
            "contract = json.loads((OUTPUT_ROOT / 'mri_training_contract.json').read_text())\n",
            "expected_status = 'SMOKE_TRAINING_AND_ONE_CASE_VALIDATION_COMPLETE' if RUN_MODE == 'SMOKE' else 'FOLD_TRAINING_AND_VALIDATION_COMPLETE'\n",
            "assert contract['status'] == expected_status and contract['fold'] == FOLD_TO_TRAIN\n",
            "assert len(contract['validated_case_ids']) == (1 if RUN_MODE == 'SMOKE' else 100)\n",
            "print(json.dumps(contract, indent=2))\n",
            "if RUN_MODE == 'SMOKE' and not contract['projection_within_10h_budget']:\n",
            "    print('WARNING: total full projection exceeds 10 hours. Do not start 100 epochs yet.')\n",
            "print('Saved output:', OUTPUT_ROOT)\n"]},
    ]
    for i, cell in enumerate(cells):
        cell["id"] = f"mri-fold{fold}-{i}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
            cell.update(execution_count=None, outputs=[])
    notebook = {"cells": cells, "metadata": original["metadata"], "nbformat": 4, "nbformat_minor": 5}
    folder = ROOT / "data/kaggle_uploads/mri_fold_submission" / f"fold{fold}" / mode.lower()
    folder.mkdir(parents=True, exist_ok=True)
    name = f"pansegai-mri-t2-fold{fold}-train-v2.ipynb"
    (folder / name).write_text(json.dumps(notebook, indent=1) + "\n")
    # The user-opened blank notebook is preserved. New names are reviewable.
    metadata = {"id": f"haleyyt/pansegai-mri-t2-fold-{fold}-training",
        "title": f"PanSegAI MRI T2 Fold {fold} Training", "code_file": name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": ["haleyyt/pansegai-mri-t2-frozen-protocol-v1", "haleyyt/pansegai-mri-t2-workflow-code-v2"],
        "kernel_sources": ["haleyyt/pansegai-mri-t2-protocol-preprocessing"],
        "competition_sources": [], "model_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (ROOT / f"notebooks/04-0{4+fold}_mri_protocol_train_fold{fold}_v2.ipynb").write_text(json.dumps(notebook, indent=1)+"\n")
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["SMOKE", "FULL"], default="SMOKE")
    p.add_argument("--fold", type=int, choices=[0, 1, 2])
    p.add_argument("--smoke-contract", type=Path)
    a = p.parse_args()
    for fold in range(3) if a.fold is None else [a.fold]:
        print(build(fold, a.mode, a.smoke_contract))
