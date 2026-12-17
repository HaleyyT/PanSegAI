"""Build and stage the E2 v2 timing pilot; preserve the original v1 notebook."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "05-03_ct_foreground_sampling_fold2_timing_v2.ipynb"


def build(mode="TIMING", approval=None):
    if mode not in ("TIMING", "FULL"):
        raise ValueError("Only TIMING or fresh FULL is supported")
    if mode == "FULL" and (not approval or approval.get("status") != "TIMING_PILOT_EXECUTION_PASS"
                          or not approval.get("capacity", {}).get("full_runtime_gate_pass")):
        raise ValueError("FULL requires reviewed passing v2 timing evidence")
    cells = []
    def markdown(text):
        cells.append(dict(cell_type="markdown", metadata={}, source=text.splitlines(True)))
    def code(text):
        compile(text, "e2-timing-notebook", "exec")
        cells.append(dict(cell_type="code", metadata={}, source=text.splitlines(True),
                          execution_count=None, outputs=[]))

    markdown("""# PanSegAI CT E2 capacity pilot and full fold 2

## Summary

The original two-epoch E2 smoke passed execution but its conservative estimate
was 12.105 hours: it charged the slower first epoch for all 100 epochs. This v2
adds evidence, not a manually reduced time limit. It measures five epochs on the
same 149 training cases and three geometry-selected held-out scans twice each.
Four warmed epochs inform a conservative training allowance; original, median
and largest sliding-window workloads inform full-volume validation capacity.
Pilot Dice is not candidate performance and never selects timing cases.

The scientific experiment stays fixed: SAMPLING 0.67, batch 2, seed 20261008,
merged labels 0->0 / 1->1 / 2->1, original plans, standard augmentation/loss,
mirrored inference and frozen fold 2. FULL starts from fresh initialisation for
100 epochs and evaluates all 74 held-out cases, with no locked/external inputs.
Probability-map export is explicitly enabled and included in timing.

## Inputs and Kaggle settings

Attach these exact private inputs:

- `haleyyt/nnu-net-msd-task07-merged-preprocessing-output`
- `haleyyt/haleyyt` (hash-verified merged frozen protocol, not slug-only trust)
- notebook output `haleyyt/pansegai-nnu-net-ct-merge-fold-2-train`

Enable Internet and CUDA GPU. The trainer uses one GPU even on T4 x2.
Use Save & Run All so artifacts under `/kaggle/working` persist in the saved
version. Do not use interactive Run All as a substitute for committed evidence.
Allow around 30-60 minutes for the timing pilot after scheduling; this is an
estimate, not a guarantee. The pilot guard is 90 minutes for training/validation.
""")
    code(f'''import time
NOTEBOOK_STARTED = time.monotonic()
RUN_MODE = {mode!r}  # TIMING: 5 epochs; FULL: fresh 100 epochs
FOLD_TO_TRAIN = 2
EXPERIMENT_ARM = "SAMPLING"
TRAINING_SEED = 20261008
TIMING_APPROVAL_JSON = {json.dumps(approval) if approval else ""!r}
assert RUN_MODE in {{"TIMING", "FULL"}}
assert (FOLD_TO_TRAIN, EXPERIMENT_ARM, TRAINING_SEED) == (2, "SAMPLING", 20261008)
''')
    markdown("""## Reproducible environment and readable implementation

The three embedded modules below are generated from readable repository source
and bound by SHA-256. E1 is reused only for unchanged integrity/evaluation
helpers; its added degradation is never invoked. The old v1 artifacts remain
historical evidence and cannot approve this changed runtime.
""")
    code('''import importlib.metadata as metadata
import subprocess, sys, json, hashlib, os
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
    sources = {name: (ROOT / "scripts" / name).read_text() for name in
               ("ct_resolution_runtime.py", "ct_sampling_runtime.py", "ct_sampling_timing_runtime.py")}
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()}
    code(f'''# Keep code, logs, contracts and predictions in committed Kaggle output.
work = Path("/kaggle/working/ct_sampling_timing_worker")
work.mkdir(exist_ok=True)
sources = {sources!r}
expected_hashes = {hashes!r}
for name, source in sources.items():
    assert hashlib.sha256(source.encode()).hexdigest() == expected_hashes[name]
    (work / name).write_text(source)
''')
    markdown("""## Execute and inspect the saved evidence

TIMING performs five real training epochs and cold/repeat validation of three
held-out cases. Selection uses frozen preprocessed geometry only. Repeated
metrics, native-grid masks and probability argmax must agree. Online validation
minibatches retain the full held-out fold, matching FULL's workload.

The estimator charges the slower of first/warmed training once, then the maximum
of four warmed epochs for the remaining 99 epochs, with a 25% margin. Validation
uses the largest measured seconds-per-tile across the selected cases, the full
74-case tile census and a 50% margin. Measured setup is added explicitly, as is
a 30-minute reporting reserve. Failure is never converted to success.
""")
    code('''output = Path(f"/kaggle/working/ct_sampling_e2_capacity_fold2_{RUN_MODE.lower()}")
command = [sys.executable, str(work / "ct_sampling_timing_runtime.py"),
           "--output-root", str(output), "--mode", RUN_MODE, "--fold", "2",
           "--arm", EXPERIMENT_ARM, "--seed", str(TRAINING_SEED)]
if RUN_MODE == "FULL":
    if not TIMING_APPROVAL_JSON:
        raise ValueError("FULL needs a reviewed passing v2 contract, not the old smoke")
    approval_path = work / "reviewed_timing_contract.json"
    approval_path.write_text(json.dumps(json.loads(TIMING_APPROVAL_JSON)))
    command += ["--approval", str(approval_path)]
command += ["--notebook-setup-seconds", str(time.monotonic() - NOTEBOOK_STARTED)]
worker_log = work / "worker.log"
with worker_log.open("w") as log:
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg"))
    try:
        while process.poll() is None:
            time.sleep(20)
            path = output / "training.log"
            print("\\n".join((path if path.exists() else worker_log).read_text().splitlines()[-8:]), flush=True)
    except BaseException:
        process.terminate()
        raise
if process.returncode:
    print(worker_log.read_text()[-16000:])
    raise RuntimeError("Pilot/full failed: preserve evidence; do not promote")
contract = json.loads((output / "experiment_contract.json").read_text())
print(json.dumps(contract, indent=2))
if RUN_MODE == "TIMING":
    print("Execution passed; full admission:", contract["capacity"]["full_runtime_gate_pass"])
    print("Projected total hours:", contract["capacity"]["projected_total_seconds"] / 3600)
''')
    markdown("""## Outputs and full-run admission

- `timing_selection.json`: all held-out shapes/tile counts and predeclared cases.
- `training.log`: five completed epoch timings (TIMING) or 100 (FULL).
- `validation_timing.json`: initial/repeat timings and unchanged metrics.
- `sampling_audit/`: actual forced/random decisions, including limited prefetch.
- `validation/*.nii.gz`, `*.npz`, `*.pkl`: native-grid masks, probabilities and geometry metadata.
- `independent_case_metrics.csv`: independently recomputed reference comparisons.
- `experiment_contract.json`: execution PASS is separate from the capacity gate.
- FULL additionally saves every-case paired results, charts and failure overlays.

Review all evidence and account quota before promotion. Only a v2 contract with
`capacity.full_runtime_gate_pass=true`, exact code/input/GPU/version/seed binding,
unchanged repeat metrics and verified exports can approve fresh FULL. Do not
decrease epochs, change the loss/augmentation, skip held-out cases, disable TTA
or replace the old failed flag by hand to meet the budget.

Geometry is only a compute-cost proxy; CPU/cache/export variability remains.
Neither this timing pilot nor a single-fold historical comparison establishes
unseen-centre generalisation. Keep all locked and external data closed.
""")
    for index, cell in enumerate(cells):
        cell["id"] = f"ct-e2-capacity-{index:02d}"
    return dict(nbformat=4, nbformat_minor=5,
                metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, cells=cells)


def stage(mode="TIMING", approval=None):
    notebook = build(mode, approval)
    target = ROOT / "data/kaggle_uploads/ct_sampling_e2/fold2/capacity_v2" / mode.lower()
    target.mkdir(parents=True, exist_ok=True)
    (target / NAME).write_text(json.dumps(notebook, indent=1) + "\n")
    metadata = dict(id="haleyyt/pansegai-ct-foreground-sampling-e2-fold-2",
                    title="PanSegAI CT Foreground Sampling E2 Fold 2", code_file=NAME,
                    language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=["haleyyt/nnu-net-msd-task07-merged-preprocessing-output", "haleyyt/haleyyt"],
                    kernel_sources=["haleyyt/pansegai-nnu-net-ct-merge-fold-2-train"],
                    competition_sources=[], model_sources=[], machine_shape="NvidiaTeslaT4")
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (ROOT / "notebooks" / NAME).write_text(json.dumps(notebook, indent=1) + "\n")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["TIMING", "FULL"], default="TIMING")
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args()
    print(stage(args.mode, json.loads(args.approval.read_text()) if args.approval else None))
