"""Build a self-contained Kaggle CT sampling experiment; default is SMOKE."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    helper = (ROOT / "scripts/ct_resolution_runtime.py").read_text()
    runtime = (ROOT / "scripts/ct_sampling_runtime.py").read_text()
    cells = []

    def markdown(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

    def code(text):
        compile(text, "ct-sampling-notebook-cell", "exec")
        cells.append({"cell_type": "code", "metadata": {}, "source": text.splitlines(True),
                      "execution_count": None, "outputs": []})

    markdown("""# PanSegAI CT E2 — foreground-focused training patch sampling

## 1. Hypothesis, not a promised improvement

The previous resolution experiment worsened results according to the reviewed
run. Preserve it as a negative result; do not stack its added degradation here.
Test whether more training crops centred on labelled foreground reduce missed
pancreas volume without unacceptable extra false positives. The target remains
**whole pancreas including labelled tumour: 0→0, 1→1, 2→1**.

This changes **training patch selection**, not patch dimensions, batch size,
architecture, loss, labels or inference. Standard nnU-Net augmentations remain.
No Tversky, stronger noise, additional resolution transform, SSL or attention.

Candidate: each training patch independently requests foreground with probability
**0.67**; the remaining requests are random crops, which may still contain pancreas.
Control: stock deterministic 0.33 oversampling. The effective stock fraction is
computed from the actual batch size: at batch size 2, it is 50%, not 33%.
Stock deterministic 0.50 would also be 50%, so that nominal change is a no-op.
Validation patch selection remains stock deterministic 0.33 in both arms.
Full-volume validation uses every held-out case, not foreground-selected slices.

0.67 is a predeclared moderate engineering trial, not a proven optimal setting.
Increased foreground exposure can increase false positives; report regressions.
""")
    markdown("""## 2. Kaggle inputs and run sequence

| Input to attach | Purpose |
|---|---|
| `haleyyt/nnu-net-msd-task07-merged-preprocessing-output` | Frozen merged CT preprocessed development arrays, plans and original-grid references |
| `haleyyt/haleyyt` (merged CT frozen protocol) | Exact manifest, labels and frozen fold membership; identity verified by SHA-256, not slug alone |
| Notebook output `haleyyt/pansegai-nnu-net-ct-merge-fold-2-train` | Historical 100-epoch fold-2 baseline for paired comparison |

Enable **CUDA GPU and Internet**. This job uses one GPU even if Kaggle offers T4×2.
Do not attach MRI/unmerged artifacts or locked/external scans. Governance checks
require the exact audited 223-case development preprocessing and 75/74/74 folds.
Fold 2 uses 149 training cases and 74 held-out validation cases.

1. Leave `RUN_MODE="SMOKE"`: two epochs on the real training fold, one held-out
   validation case, then repeat that same case to measure warm inference time.
2. Save & Run All; inspect logs, masks, sampling audit and `experiment_contract.json`.
   Low smoke Dice is not a trained-model quality estimate.
3. After a PASS and a passing ≤10-hour projection, download that contract. Paste
   its **JSON text** into `SMOKE_APPROVAL_JSON`, set `RUN_MODE="FULL"`, and Save &
   Run All again. FULL starts fresh: 100 epochs, all 74 held-out cases.
4. A changed fold, arm, seed, runtime/helper hash or input requires a new smoke.

The 10-hour execution guard covers training and validation, not package installation
or final reporting. Capacity projections are conservative estimates, not guarantees;
leave additional margin under Kaggle's session cap and check available GPU quota.
Never bypass a failed timing gate or claim a timed-out run is complete.
""")
    code('''# The only settings to edit. Do not manually alter the trainer's epoch count.
RUN_MODE = "SMOKE"  # "SMOKE" or "FULL"
FOLD_TO_TRAIN = 2
EXPERIMENT_ARM = "SAMPLING"  # "CONTROL" for a separate stock-sampling rerun
TRAINING_SEED = 20261008
SMOKE_APPROVAL_JSON = ""  # FULL: paste the downloaded contract JSON inside triple quotes
assert RUN_MODE in {"SMOKE", "FULL"}
assert FOLD_TO_TRAIN in {0, 1, 2}
assert EXPERIMENT_ARM in {"SAMPLING", "CONTROL"}
''')
    markdown("## 3. Pinned environment and embedded, reviewable code\nThe helper supplies integrity/evaluation and held-out timing only; E1 image degradation is not called.")
    code('''import importlib.metadata as metadata
import subprocess, sys, json, hashlib, os, time
from pathlib import Path
def installed(name):
    try:
        return metadata.version(name).split("+")[0]
    except metadata.PackageNotFoundError:
        return None
requirements = {"nnunetv2": "2.8.1", "batchgeneratorsv2": "0.3.5", "torch": "2.10.0"}
missing = [f"{name}=={version}" for name, version in requirements.items() if installed(name) != version]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True, timeout=1200)
''')
    code(f'''# Generated from readable repository scripts; verify the embedded code before execution.
work = Path("/kaggle/working/ct_sampling_worker")
work.mkdir(parents=True, exist_ok=True)
helper_source = {helper!r}
runtime_source = {runtime!r}
assert hashlib.sha256(helper_source.encode()).hexdigest() == {hashlib.sha256(helper.encode()).hexdigest()!r}
assert hashlib.sha256(runtime_source.encode()).hexdigest() == {hashlib.sha256(runtime.encode()).hexdigest()!r}
(work / "ct_resolution_runtime.py").write_text(helper_source)
(work / "ct_sampling_runtime.py").write_text(runtime_source)
''')
    markdown("## 4. Execute with visible logs\nAn existing output folder is rejected to prevent accidentally reusing a checkpoint. Use a fresh saved run.")
    code('''output = Path(f"/kaggle/working/ct_sampling_e2_fold{FOLD_TO_TRAIN}_{EXPERIMENT_ARM.lower()}_{RUN_MODE.lower()}")
command = [sys.executable, str(work / "ct_sampling_runtime.py"), "--output-root", str(output),
           "--mode", RUN_MODE, "--fold", str(FOLD_TO_TRAIN), "--arm", EXPERIMENT_ARM,
           "--seed", str(TRAINING_SEED)]
if RUN_MODE == "FULL":
    if not SMOKE_APPROVAL_JSON.strip():
        raise ValueError("Paste reviewed smoke evidence first; FULL is not approved automatically")
    approval = work / "reviewed_smoke_contract.json"
    approval.write_text(json.dumps(json.loads(SMOKE_APPROVAL_JSON)))
    command += ["--smoke-approval", str(approval)]
env = dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
worker_log = work / "worker.log"
with worker_log.open("w") as handle:
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
    try:
        while process.poll() is None:
            time.sleep(30)
            log = output / "training.log"
            print("\\n".join((log if log.exists() else worker_log).read_text().splitlines()[-6:]), flush=True)
    except BaseException:
        process.terminate()
        raise
if process.returncode:
    print(worker_log.read_text()[-16000:])
    raise RuntimeError("Experiment failed: inspect saved logs; do not promote it")
contract = json.loads((output / "experiment_contract.json").read_text())
print(json.dumps(contract, indent=2))
''')
    markdown("""## 5. Outputs, interpretation and acceptance

| Output | Meaning / next use |
|---|---|
| `experiment_contract.json`, `run_intent.json`, `sampling_policy.json` | Code/input/seed/fold/epoch evidence; smoke gate and reproducible configuration |
| `sampling_audit/`, `sampling_audit_summary.json` | Observed foreground requests from initial worker batches; includes prefetch, not a full epoch census |
| `nnUNet_results/.../checkpoint_final.pth`, `validation/` | Newly trained checkpoint and held-out full-volume masks, not cached historical predictions |
| `independent_case_metrics.csv` | Original-grid Dice, IoU, precision, recall and volume errors independently checked against nnU-Net |
| FULL: `paired_case_changes.csv`, `paired_comparison_summary.json` | Every validation case compared with the historical baseline; no cherry-picking |
| FULL: `paired_performance_and_tradeoffs.png`, `error_overlays/`, `Result_Interpretation.md` | Misses versus extra foreground, tail failures and largest regressions; overlays are qualitative normalised/resampled CT |

Keep the candidate only if development evidence supports it: inspect Dice alongside
recall, precision, missed/extra volume and the worst regressions. Historical-baseline
comparison is useful but its seed is unknown. A same-seed **CONTROL** rerun makes
attribution stronger; further seeds/folds assess retraining variability.
This first notebook is a fold-2 pilot, not complete OOF or proof of multicentre
generalisation. Do not tune against locked/internal or external test results.
If it worsens, record the failure and retain the original baseline.

Primary implementation reference: [nnU-Net v2.8.1 loader](https://github.com/MIC-DKFZ/nnUNet/blob/v2.8.1/nnunetv2/training/dataloading/data_loader.py)
and [trainer](https://github.com/MIC-DKFZ/nnUNet/blob/v2.8.1/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py).
""")
    for index, cell in enumerate(cells):
        cell["id"] = f"ct-sampling-{index:02d}"
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "cells": cells}


if __name__ == "__main__":
    target = ROOT / "notebooks/05-03_ct_foreground_sampling_fold2_v1.ipynb"
    target.write_text(json.dumps(build(), indent=1) + "\n")
    print(target)
