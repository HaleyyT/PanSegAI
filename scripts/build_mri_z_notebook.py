"""Build a standalone, private Kaggle MRI acquisition notebook with guarded FULL."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "05-04_mri_bounded_z_acquisition_fold2_v1.ipynb"
MODULES = ("mri_z_acquisition.py", "mri_z_runtime.py", "mri_z_analysis.py")


def build(mode="SMOKE", arm="Z_ACQUISITION", approval=None, available_gpu_hours=None):
    if mode not in ("SMOKE", "FULL") or arm not in ("Z_ACQUISITION", "CONTROL"):
        raise ValueError("Only the registered MRI acquisition/control arms and SMOKE/FULL modes are supported")
    sources = {name: (ROOT / "scripts" / name).read_text() for name in MODULES}
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()}
    if mode == "FULL":
        if (not approval or approval.get("status") != "MRI_Z_SMOKE_EXECUTION_PASS"
                or approval.get("arm") != arm or approval.get("epochs") != 5
                or approval.get("seed") != 20261008 or approval.get("fold") != 2
                or not approval.get("capacity", {}).get("full_runtime_gate_pass")):
            raise ValueError("FULL requires exact reviewed MRI smoke evidence for this arm")
        if any(approval.get("binding", {}).get(key) != hashes[name] for key, name in
               [("runtime_sha256", "mri_z_runtime.py"), ("operator_sha256", "mri_z_acquisition.py"), ("analysis_sha256", "mri_z_analysis.py")]):
            raise ValueError("Code changed since smoke; repeat smoke before FULL")
        seconds = approval["capacity"]["projected_total_seconds"]
        # Two GPUs are allocated by the T4x2 machine, though training uses one.
        # Require a conservative two-GPU-hour allowance unless the actual
        # account meter establishes a different policy in a separate revision.
        required_hours = 2 * seconds / 3600 + 2
        if (not math.isfinite(seconds) or seconds > 36000 or available_gpu_hours is None
                or not math.isfinite(available_gpu_hours) or available_gpu_hours < required_hours):
            raise ValueError(f"Verify account GPU quota before FULL: conservative requirement {required_hours:.2f} GPU hours")
    cells = []
    def md(text):
        cells.append(dict(cell_type="markdown", metadata={}, source=text.splitlines(True)))
    def code(text):
        compile(text, "mri-acquisition-notebook", "exec")
        cells.append(dict(cell_type="code", metadata={}, source=text.splitlines(True), execution_count=None, outputs=[]))

    md("""# PanSegAI MRI: bounded through-plane acquisition robustness

## Summary: what this notebook does

This notebook tests one image-only training intervention for the source-defined
T2 pancreas target. We simulate modest extra Z-axis sampling loss, keeping the
approved label bytes, frozen split, preprocessing, architecture, loss and
inference unchanged. CONTROL uses the same seeded infrastructure without the
operator. Nothing here is a proven performance improvement before evaluation.

The three-fold baseline covers 300 development cases with mean OOF Dice 0.8425.
There are 14 cases below 0.70 and six below 0.50. High-anisotropy cases average
about 0.807 versus 0.854 in the remaining group. That association motivates a
test, not a diagnosis or a guarantee. All five centres are represented during
training: these folds test known-centre case robustness, not unseen-centre
generalisation. NYU/MCF contribute 81.7% of development cases. Ansh's separate
source-balanced sampling experiment is not combined with this candidate.

## Scientific reasoning and research boundary

Stock nnU-Net already has brightness, contrast, gamma, blur and in-plane low
resolution. Its reviewed dummy-2D low-resolution transform excludes Z. We add
only a bounded Z acquisition operator: incremental blur, coarse random-phase
sampling and reconstruction at the original voxel centres. This can remove
information; it cannot restore details absent from coarse native scans.

[SynthSeg](https://arxiv.org/abs/2107.09559) supports acquisition randomisation
as a broad MRI robustness principle, chiefly in brain imaging.
[BigAug](https://arxiv.org/abs/1906.03347) supports image-quality augmentation
across unseen medical domains, but studied a transform bundle and different
anatomy. Neither proves this exact pancreas intervention.
[PanSegNet](https://arxiv.org/html/2405.12367v2) motivates genuinely centre-held-out
evaluation; its published scores are not directly comparable to our folds.

The user-supplied evidence review is
`docs/private/PanSegAI_CT_MRI_Generalisation_Evidence_Review_2026-10-11.md`.
Its acquisition policy is retained: p=0.15, training-only p90 cap <=8 mm,
max(native Z, planned Z) base, target <=1.5x base, incremental sigma <=0.75 voxels.

## Important technical revision: real-volume halo

The implementation fetches actual neighbouring Z slices around a sampled crop
and reflects only at the true volume boundary. It runs before the unchanged
dummy-2D spatial chain, so real halo data are available. This is a declared
placement revision from the research proposal's post-2D-to-3D position; it is
registered before new outcomes. X/Y geometry is not resampled by our operator,
the segmentation is untouched, and case sampling/stock RNG streams are preserved.
Both arms share the same loader and audit scaffolding. No CT degradation code,
Tversky loss, ROI crop or largest-component cleanup is added.
""")
    code(f'''import time
NOTEBOOK_STARTED = time.monotonic()
RUN_MODE = {mode!r}
EXPERIMENT_ARM = {arm!r}
FOLD_TO_TRAIN = 2
TRAINING_SEED = 20261008
SMOKE_APPROVAL_JSON = {json.dumps(approval) if approval else ""!r}
VERIFIED_AVAILABLE_GPU_HOURS = {available_gpu_hours!r}
assert RUN_MODE in {{"SMOKE", "FULL"}}
assert EXPERIMENT_ARM in {{"Z_ACQUISITION", "CONTROL"}}
''')
    md("""## Exact inputs and persistent Kaggle settings

Attach the existing private frozen MRI protocol and workflow-code datasets:
`haleyyt/pansegai-mri-t2-frozen-protocol-v1` and
`haleyyt/pansegai-mri-t2-workflow-code-v2`, plus the completed notebook output
`haleyyt/pansegai-mri-t2-protocol-preprocessing`.
No raw re-upload, CT inputs, locked images or external evaluation are needed.
Enable GPU T4 x2 and Internet. Training uses one GPU, not distributed training.
Use **Save & Run All**; all evidence stays under `/kaggle/working`.

Dependency installation, full preprocessing hash verification, training,
inference/export and reporting are counted in runtime. Smoke is expected to
take tens of minutes, not guaranteed. The training/validation smoke guard is
90 minutes. FULL is admitted only under a conservative 10-hour projection,
quota verification and exact source/input/software/GPU/seed agreement. A
process-group timeout protects the job; no 12-hour-limit guarantee is implied.
""")
    code('''import hashlib, json, os, subprocess, sys
from pathlib import Path
import importlib.metadata as metadata
def installed(name):
    try: return metadata.version(name).split("+")[0]
    except metadata.PackageNotFoundError: return None
required = {"nnunetv2": "2.8.1", "batchgeneratorsv2": "0.3.5", "torch": "2.10.0"}
missing = [f"{name}=={version}" for name, version in required.items() if installed(name) != version]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True, timeout=1200)
markers = list(Path("/kaggle/input").rglob("mri_workflow_code.json"))
if len(markers) != 1:
    raise ValueError("Attach exactly one original MRI workflow code dataset")
CODE_ROOT = markers[0].parent
index = json.loads((CODE_ROOT / "integrity.json").read_text())
actual = {str(p.relative_to(CODE_ROOT)) for p in CODE_ROOT.rglob("*") if p.is_file() and p.name != "integrity.json"}
if actual != set(index):
    raise ValueError("MRI workflow inventory mismatch")
for relative, expected in index.items():
    path = (CODE_ROOT / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(CODE_ROOT.resolve()):
        raise ValueError("Unsafe workflow package path")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("MRI workflow source checksum mismatch")
''')
    md("""## Readable, hash-bound implementation

The three modules below are embedded from reviewed local source. Their hashes
bind the smoke approval to the exact operator, runtime and evaluator. Historical
notebooks, preprocessing, labels, predictions and checkpoints are not overwritten.
""")
    code(f'''WORK = Path("/kaggle/working/mri_z_worker")
WORK.mkdir(exist_ok=True)
SOURCES = {sources!r}
HASHES = {hashes!r}
for name, source in SOURCES.items():
    assert hashlib.sha256(source.encode()).hexdigest() == HASHES[name]
    (WORK / name).write_text(source)
''')
    if mode == "FULL":
        code('''# Freeze the full input inventory too, not merely its descriptive contract.
# This is the original authority independently reviewed for the successful smoke.
indexes = list(Path("/kaggle/input").rglob("artifact_integrity.json"))
if len(indexes) != 1 or hashlib.sha256(indexes[0].read_bytes()).hexdigest() != "7584881f8d2550cfd993b8bc53461e8e82f3aa14c53874c1b890363882db9b80":
    raise ValueError("MRI preprocessing payload index changed since reviewed smoke; do not train")
''')
    md("""## End-to-end smoke and capacity gate

SMOKE performs five real epochs on all 200 eligible training cases. The normal
online validation pool remains all 100 held-out cases. Final full-volume export
checks use the first held-out ID plus median/largest sliding-window workloads,
each twice without intervening training. Selection uses geometry, not Dice.
The first case supplies the requested end-to-end one-case check; two additional
timing probes prevent trusting one small scan for the entire validation budget.

Expect native-grid binary NIfTI masks, class-probability NPZs, matching argmax,
finite training losses, unchanged repeat confusion counts, checkpoint identity,
training-only augmentation audits and real before/after training QC panels.
Smoke Dice is not an accuracy or improvement result. Full admission charges
startup once, the slowest of four warmed epochs with 25% margin, all 100 scans'
tile census with 50% validation margin and per-volume overhead, plus measured
setup and a 30-minute reporting reserve. Never edit a failed flag by hand.
""")
    code('''OUTPUT = Path(f"/kaggle/working/mri_z_fold2_{EXPERIMENT_ARM.lower()}_{RUN_MODE.lower()}_v1")
env = dict(os.environ, PYTHONPATH=str(WORK) + os.pathsep + str(CODE_ROOT / "scripts") + os.pathsep + str(CODE_ROOT / "src"),
           PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
command = [sys.executable, "-u", str(WORK / "mri_z_runtime.py"), "--mode", RUN_MODE,
           "--arm", EXPERIMENT_ARM, "--fold", "2", "--seed", str(TRAINING_SEED), "--output-root", str(OUTPUT)]
if RUN_MODE == "FULL":
    approval_path = WORK / "reviewed_smoke_contract.json"
    approval_path.write_text(SMOKE_APPROVAL_JSON)
    command += ["--approval", str(approval_path)]
command += ["--notebook-setup-seconds", str(time.monotonic() - NOTEBOOK_STARTED)]
worker_log = WORK / "worker.log"
with worker_log.open("w") as log:
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        while process.poll() is None:
            time.sleep(20)
            print("\\n".join(worker_log.read_text().splitlines()[-8:]), flush=True)
    except BaseException:
        import signal
        os.killpg(process.pid, signal.SIGTERM)
        raise
if process.returncode:
    print(worker_log.read_text()[-18000:])
    raise RuntimeError("MRI experiment failed; preserve evidence and do not promote")
contract = json.loads((OUTPUT / "experiment_contract.json").read_text())
assert contract["status"] == ("MRI_Z_SMOKE_EXECUTION_PASS" if RUN_MODE == "SMOKE" else "MRI_Z_FULL_EXECUTION_PASS")
print(json.dumps(contract, indent=2))
if RUN_MODE == "SMOKE":
    print("Conservative projected hours:", contract["capacity"]["projected_total_seconds"] / 3600)
    print("Full admission flag:", contract["capacity"]["full_runtime_gate_pass"])
''')
    md("""## Full development execution and meaningful-result gate

FULL always starts fresh: 100 epochs x250 updates, 200 training cases, all 100
held-out fold-2 cases, final checkpoint, mirrored probability exports and no
postprocessing. Do not resume smoke weights or change epochs to meet the budget.
A full candidate result still needs a fresh same-seed CONTROL before attributing
a change to acquisition augmentation. Historical baseline comparison is context,
not a causal A/B. Initial parameter hashes and case audit order are reviewable;
CUDA/compile/asynchronous worker nondeterminism is not claimed eliminated.

The requested substantial benefit is an **engineering target**, not a clinical
MCID or forecast: centre-macro Dice gain >=0.02, or a >=0.05 gain in lower-decile
Dice with positive macro Dice. Do not call a small Dice gain meaningful success
if precision/recall, FP/FN volume, mean finite-case HD95, empty cases or severe
failures worsen. Report every case delta, conditional centre-stratified paired
bootstrap interval, per-centre harms and all new severe threshold crossings.
The analysis module contains the fixed gate; do not relax it after predictions.

Primary evidence: `experiment_contract.json`, `augmentation_policy.json`,
`training.log`, `augmentation_audit/`, `training_acquisition_qc/`, timing JSON,
native masks/probabilities and `independent_case_metrics.csv`.
FULL adds `case_metrics_with_centres.csv`, `full_metrics_summary.json` and
`centre_and_failure_summary.png`. Paired comparison runs only after both arms
are complete and scientifically matched. Preserve null/negative results.

Do not average all three existing fold models on these development cases and
call it OOF. A genuinely unseen-centre claim needs a separately registered LOCO
study with training-centre-only planning, or compatible untouched external data
after recipe freeze. Locked/external cases remain closed in this experiment.
""")
    for i, cell in enumerate(cells):
        cell["id"] = f"mri-z-{i:02d}"
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}


def stage(mode="SMOKE", arm="Z_ACQUISITION", approval=None, available_gpu_hours=None):
    notebook = build(mode, arm, approval, available_gpu_hours)
    target = ROOT / "data/kaggle_uploads/mri_z_acquisition/fold2" / arm.lower() / mode.lower()
    target.mkdir(parents=True, exist_ok=True)
    (target / NAME).write_text(json.dumps(notebook, indent=1) + "\n")
    slug = "pansegai-mri-z-acquisition-fold-2" if arm == "Z_ACQUISITION" else "pansegai-mri-z-matched-control-fold-2"
    metadata = dict(id=f"haleyyt/{slug}", title="PanSegAI MRI Z Acquisition Fold 2" if arm == "Z_ACQUISITION" else "PanSegAI MRI Z Matched Control Fold 2",
            code_file=NAME, language="python", kernel_type="notebook", is_private=True,
            enable_gpu=True, enable_tpu=False, enable_internet=True, machine_shape="NvidiaTeslaT4",
            dataset_sources=["haleyyt/pansegai-mri-t2-frozen-protocol-v1", "haleyyt/pansegai-mri-t2-workflow-code-v2"],
            kernel_sources=["haleyyt/pansegai-mri-t2-protocol-preprocessing"], competition_sources=[], model_sources=[])
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if arm == "Z_ACQUISITION":
        (ROOT / "notebooks" / NAME).write_text(json.dumps(notebook, indent=1) + "\n")
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["SMOKE", "FULL"], default="SMOKE")
    p.add_argument("--arm", choices=["Z_ACQUISITION", "CONTROL"], default="Z_ACQUISITION")
    p.add_argument("--approval", type=Path)
    p.add_argument("--available-gpu-hours", type=float)
    a = p.parse_args()
    approval = json.loads(a.approval.read_text()) if a.approval else None
    print(stage(a.mode, a.arm, approval, a.available_gpu_hours))
