"""Build disabled sequential CT notebooks and their checkpoint-transfer pilot.

Never uploads, changes an existing notebook, or submits a GPU job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import build_appearance_notebooks as original

ROOT = Path(__file__).resolve().parents[1]
NAMES = dict(PILOT_CHAIN="05-08_ct_appearance_transfer_pilot_v1.ipynb",
             TRAIN="05-09_ct_appearance_training_stage_v1.ipynb",
             EVALUATE="05-10_ct_appearance_evaluation_stage_v1.ipynb")


def sources():
    values = original.sources()
    values["ct_appearance_staged_runtime.py"] = (ROOT / "scripts/ct_appearance_staged_runtime.py").read_text()
    return values


def build(stage, approval=None, review=None, quota=None, training_contract_sha256=None):
    if stage not in NAMES:
        raise ValueError("Unknown sequential stage")
    embedded = sources()
    hashes = {n: hashlib.sha256(v.encode()).hexdigest() for n, v in embedded.items()}
    mode = "PILOT" if stage == "PILOT_CHAIN" else "FULL"
    if approval is not None:
        import ct_appearance_staged_runtime as runtime
        if approval.get("binding", {}).get("source_sha256") != hashes:
            raise ValueError("Rebuild requires this exact staged implementation's pilot")
        capacity = runtime.approve_full(approval, review or {}, approval["binding"], approval["split"],
                                       approval["validated_cases"], approval["workloads"])
        required = capacity["combined_seconds"] if stage == "TRAIN" else capacity["evaluation_stage_seconds"]
        runtime.quota_gate(quota or {}, required)
    cells = []
    def md(value):
        cells.append(dict(cell_type="markdown", metadata={}, source=value.splitlines(True)))
    def code(value):
        compile(value, "ct-sequential-notebook", "exec")
        cells.append(dict(cell_type="code", metadata={}, source=value.splitlines(True), execution_count=None, outputs=[]))
    md(f"""# PanSegAI CT bounded appearance — {stage}, sequential execution v1

Prepared for Haley. **Execution disabled.** This is the existing CT APPEARANCE
candidate, fold 2, seed 20261008, not a new augmentation or accepted improvement.

## Scope and explicit budget amendment

TRAIN: fresh 100 epochs on all 149 eligible training cases with the SAME 74-case
online-validation pool. Save FINAL checkpoint; defer only final full-volume
inference. EVALUATE: load that exact hash-bound checkpoint without retraining;
infer/export ALL 74 held-out DEVELOPMENT cases with unchanged mirroring/TTA,
tile step, native-grid masks and normalised binary probabilities. Compute Dice,
FP/FN mL and the frozen repository HD95 mm. Empty/infinite-distance failures
are retained. Labels remain 0→0, 1→1, 2→1 (whole pancreas including tumour).
No locked/external data. No inference/postprocessing/sampler/loss changes.

The original single-session CT smoke projection was **11.84 hours and FAILED**
its 10-hour end-to-end gate. That evidence is NOT overwritten or promoted.
This separate protocol permits up to 10 hours **PER NOTEBOOK**; combined time
and quota are higher. Preliminary ~8.3-hour training/~4.1-hour evaluation
allowances are unverified for this implementation until the new pilot review.
No promise of successful completion or accuracy/generalisation improvement.

## Required pilot and handover

PILOT_CHAIN trains FIVE fresh epochs on the same full eligible pools, writes a
portable allow-listed checkpoint package, then invokes a separate evaluation
worker that re-loads that exact checkpoint. It infers three geometry-selected
held-out cases twice, with no intervening training. It tests serialised transfer
in a new worker in the same saved Kaggle session, not a separate mounted-output
session. FULL evaluation additionally fails closed on the exact saved training
contract hash and all transfer-file hashes. A pilot PASS is technical evidence,
not trained-model performance. Old SMOKE/ONE_CASE contracts cannot approve FULL.

Use GPU T4×2, Internet on, original pinned image and private inputs:
`haleyyt/nnu-net-msd-task07-merged-preprocessing-output`, `haleyyt/haleyyt`.
EVALUATE additionally needs the reviewed exact TRAIN saved-version output.
Do not attach raw/locked/external data, grant access, or launch a CONTROL arm.
Check current account, other active jobs and quota; TRAIN admission reserves
both future stages plus headroom. Quota planning uses observed Kaggle session
hours, not an assumed per-device double charge. The older gate remains intact.
""")
    code(f'''EXECUTE = False
MODALITY = "CT"
EXPERIMENT_ARM = "APPEARANCE"
RUN_MODE = {mode!r}
STAGE = {stage!r}
FOLD = 2
SEED = 20261008
STAGED_PILOT = {approval!r}
INDEPENDENT_REVIEW = {review!r}
EXECUTING_ACCOUNT_QUOTA = {quota!r}
TRAINING_CONTRACT_SHA256 = {training_contract_sha256!r}
# Exact file under the attached reviewed TRAIN saved-version output, not a glob.
TRAINING_CONTRACT_PATH = None
assert (MODALITY, EXPERIMENT_ARM, FOLD, SEED) == ("CT", "APPEARANCE", 2, 20261008)
if not EXECUTE:
    print("Disabled: no installs, input reads, GPU work, training or inference.")
''')
    code('''if EXECUTE:
    import os, sys, json, hashlib, subprocess, time
    from pathlib import Path
    import importlib.metadata as metadata
    NOTEBOOK_STARTED = time.monotonic()
    def installed(name):
        try: return metadata.version(name).split("+")[0]
        except metadata.PackageNotFoundError: return None
    required = {"nnunetv2": "2.8.1", "batchgeneratorsv2": "0.3.5", "torch": "2.10.0"}
    missing = [f"{n}=={v}" for n, v in required.items() if installed(n) != v]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True, timeout=1200)
''')
    code(f'''if EXECUTE:
    WORK = Path("/kaggle/working/ct_appearance_sequential_worker_v1")
    if WORK.exists():
        raise ValueError("Require a fresh saved session; preserve existing outputs")
    WORK.mkdir()
    SOURCES = {embedded!r}
    HASHES = {hashes!r}
    for name, value in SOURCES.items():
        if hashlib.sha256(value.encode()).hexdigest() != HASHES[name]:
            raise ValueError("Embedded source changed")
        (WORK / name).write_text(value)
    (WORK / "embedded_source_hashes.json").write_text(json.dumps(HASHES, indent=2))
''')
    code('''if EXECUTE:
    OUTPUT = Path(f"/kaggle/working/ct_appearance_sequential_{STAGE.lower()}_v1")
    command = [sys.executable, "-u", str(WORK / "ct_appearance_staged_runtime.py"),
               "--stage", STAGE, "--mode", RUN_MODE, "--output-root", str(OUTPUT)]
    if RUN_MODE == "FULL":
        for name, value in [("approval", STAGED_PILOT), ("review", INDEPENDENT_REVIEW), ("quota", EXECUTING_ACCOUNT_QUOTA)]:
            if not value:
                raise ValueError("New staged pilot/review/quota required; FULL is not admitted")
            path = WORK / (name + ".json")
            path.write_text(json.dumps(value, allow_nan=False))
            command += ["--" + name, str(path)]
    if STAGE == "EVALUATE":
        if not TRAINING_CONTRACT_SHA256:
            raise ValueError("Attach exact reviewed TRAIN output and pin its contract hash")
        if TRAINING_CONTRACT_PATH is None:
            matches = [p for p in Path("/kaggle/input").rglob("experiment_contract.json")
                       if hashlib.sha256(p.read_bytes()).hexdigest() == TRAINING_CONTRACT_SHA256]
            if len(matches) != 1:
                raise ValueError("Exactly one attached TRAIN contract must match the reviewed hash")
            TRAINING_CONTRACT_PATH = str(matches[0])
        command += ["--training-contract", TRAINING_CONTRACT_PATH,
                    "--training-contract-sha256", TRAINING_CONTRACT_SHA256]
    command += ["--notebook-setup-seconds", str(time.monotonic() - NOTEBOOK_STARTED)]
    env = dict(os.environ, PYTHONPATH=str(WORK), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               MPLBACKEND="Agg", MPLCONFIGDIR="/kaggle/working/mpl_ct_sequential")
    with (WORK / "worker.log").open("w") as stream:
        process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                time.sleep(20)
                print("\\n".join((WORK / "worker.log").read_text().splitlines()[-8:]), flush=True)
        except BaseException:
            import signal
            os.killpg(process.pid, signal.SIGTERM)
            raise
    if process.returncode:
        print((WORK / "worker.log").read_text()[-18000:])
        raise RuntimeError("Stage failed; preserve outputs; no automatic repair/retry")
    print((OUTPUT / "experiment_contract.json").read_text())
    print("Technical stage evidence only; no performance/adoption claim.")
''')
    md("""## Acceptance and next stage

TRAIN PASS is NOT complete model evaluation. EVALUATE must verify the exact
FINAL checkpoint and completed epoch count, source/input bindings and split.
PILOT requires independent review of all final/cold/warm native masks/NPZ,
repeated confusion counts, original references, finite checkpoint/losses,
training-only augmentation QC and labels/padding audits. Recompute both stage
projections and check measured setup, not just stored booleans. No blind retries.

Only after that separate named review and fresh account quota may TRAIN FULL
run once. After independently verifying TRAIN, pin its exact saved output and
contract/checkpoint hashes, then EVALUATE FULL may run once. Do not run B before
A completes or launch a duplicate MRI run. Matched fresh CONTROL comparison,
scientific acceptance, external evaluation and deployment remain separate.
""")
    for i, cell in enumerate(cells):
        cell["id"] = f"ct-sequential-{stage.lower()}-{i:02d}"
    return dict(nbformat=4, nbformat_minor=5,
                metadata={"kernelspec": dict(display_name="Python 3", language="python", name="python3")}, cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=ROOT / "notebooks")
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for stage, name in NAMES.items():
        path = args.output_directory / name
        if path.exists():
            raise ValueError("Preserve prior build; choose a fresh output directory")
        path.write_text(json.dumps(build(stage), indent=1) + "\n")
        print(path)
