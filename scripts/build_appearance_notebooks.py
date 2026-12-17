"""Build exactly two execution-disabled notebooks; never upload or submit jobs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("bounded_appearance_augmentation.py", "appearance_evaluation.py", "appearance_augmentation_runtime.py",
           "ct_resolution_runtime.py", "mri_z_runtime.py", "mri_z_acquisition.py", "mri_z_analysis.py")
NAMES = dict(CT="05-06_ct_bounded_appearance_fold2_v1.ipynb", MRI="05-07_mri_bounded_appearance_fold2_v1.ipynb")


def sources():
    values = {name: (ROOT / "scripts" / name).read_text() for name in MODULES}
    values["pansegai_generalisation_frozen.py"] = (ROOT / "src/pansegai/evaluation/generalisation.py").read_text()
    return values


def build(modality, arm="CONTROL", mode="SMOKE", approval=None, review=None, quota=None):
    if modality not in NAMES or arm not in ("CONTROL", "APPEARANCE") or mode not in ("ONE_CASE", "SMOKE", "FULL"):
        raise ValueError("Unknown modality/arm/mode")
    embedded = sources()
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in embedded.items()}
    # Full runtime independently recomputes all gates against current inputs/GPU.
    # Builder intentionally cannot turn old evidence into a ready FULL notebook.
    if mode == "FULL":
        if (not approval or approval.get("status") != "APPEARANCE_SMOKE_EXECUTION_PASS"
                or approval.get("modality") != modality or approval.get("arm") != arm
                or approval.get("binding", {}).get("source_sha256") != hashes
                or not review or not quota):
            raise ValueError("FULL needs this exact arm's new reviewed smoke, source hashes and quota")
        # Load heavy training libraries only when an actual approval is staged.
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import appearance_augmentation_runtime as runtime
        runtime.validate_approval(approval, review, approval["binding"], approval["split"],
                                  approval["validated_cases"], approval["workloads"], modality, arm, quota)
    cells = []
    def md(value):
        cells.append(dict(cell_type="markdown", metadata={}, source=value.splitlines(True)))
    def code(value):
        compile(value, "appearance-notebook", "exec")
        cells.append(dict(cell_type="code", metadata={}, source=value.splitlines(True), execution_count=None, outputs=[]))
    train, val = (149, 74) if modality == "CT" else (200, 100)
    probability = ".10" if modality == "CT" else ".15"
    md(f"""# PanSegAI {modality}: bounded appearance augmentation — experimental v1

**Prepared by Haley; proposed new ablation, not an accepted improvement.**
This is training-image augmentation only: **retraining is required**. No patch
sampling, loss, architecture, label, split, postprocessing or inference change.
Nothing is executed by default. This notebook does not submit any Kaggle job.

**Selected stage: {mode}, arm {arm}.** `ONE_CASE` is a minimal technical smoke:
one epoch on the unchanged eligible training pool, normal online validation,
and ONE held-out native-grid export inferred twice. It does not train on one
patient, change the split, or establish full-run capacity. A passing ONE_CASE
cannot approve FULL: the separate five-epoch/three-case SMOKE is still required.

## 1. Purpose and honest expectations

Can mild variation of local appearance reduce texture dependence without
increasing missed pancreas or excess foreground? Existing CT resolution and
MRI Z studies did not justify adoption; sampling studies are not repeated.
Stock nnU-Net already includes intensity/noise/blur/low-resolution transforms.
This adds a DISTINCT bounded residual random-convolution operator, not more
foreground sampling, through-plane degradation, bias-field or contrast tuning.

[Scholz et al., Radiology: AI, DOI 10.1148/ryai.240502](https://pubs.rsna.org/doi/10.1148/ryai.240502)
and [the authors' implementation](https://github.com/ai-idt/rc_aug) motivate
appearance randomisation. Their abdominal CT-to-MRI/brain experiments do NOT
establish benefit on our pancreas task. This is an original conservative
adaptation, NOT their exact algorithm, calibrated scanner simulation or
reproduction. No paper datasets, weights or external/AMOS data are loaded.

**Proposed operator:** training-patch probability {probability}; two random
1×3×3 filters shared across slices; no Z mixing; residual mix 0.05–0.15;
pointwise change capped at 10% of the patch's sampled p1–p99 intensity span;
original intensity range retained. Padding and a two-pixel receptive-field
border remain unchanged. Labels are untouched. Bounds do not prove anatomical
plausibility: inspect training QC before approving FULL. Parameters are
predeclared engineering choices, not known optimums. Existing stock transforms
still follow this operator; the bound applies to this operator, not their sum.

## 2. Matched experiment, scope and controls

Start with **CONTROL SMOKE**, then **APPEARANCE SMOKE** in a fresh saved session.
Each smoke trains five epochs on the entire {train}-case frozen training pool
and retains all {val} online-validation cases. Final exports cover three
geometry-selected held-out scans (first ID, median/largest tile workloads),
each inferred twice with no intervening training. The first is the one-case
end-to-end check; two probes improve capacity estimation. Smoke Dice is NOT a
model performance result. Pool membership is not an exhaustive exposure census.

FULL starts fresh for 100 epochs, 250 updates/epoch, and exports **all {val}**
held-out development cases. Both arms require their OWN newly reviewed smoke,
matching code/data/environment/GPU hashes and capacity ≤10 hours, including
setup, validation margins and reporting reserve. Never reuse E1/E2/Z approval.
Fixed fold 2, seed 20261008. Training uses one GPU; the T4x2 machine allocation
has a conservative two-GPU-hour-per-wall-hour allowance plus headroom, not a
claim about billing. Check the executing account and reserve unfinished jobs.

The 100-epoch control is a **new within-recipe ablation**, not Ansh's stronger
200-epoch CT reference. Do not claim the augmentation beats that reference.
Asynchronous workers/CUDA can still vary despite matching initial weights.
Locked internal and external test sets remain closed; no unseen-centre claim.
""")
    code(f'''# Change EXECUTE only after reading the protocol and checking account resources.
EXECUTE = False
MODALITY = {modality!r}
EXPERIMENT_ARM = {arm!r}  # CONTROL first, then APPEARANCE in a FRESH saved session
RUN_MODE = {mode!r}
FOLD = 2
SEED = 20261008
SMOKE_APPROVAL = {approval!r}
INDEPENDENT_REVIEW = {review!r}
EXECUTING_ACCOUNT_QUOTA = {quota!r}
assert (FOLD, SEED) == (2, 20261008)
assert EXPERIMENT_ARM in {{"CONTROL", "APPEARANCE"}}
assert RUN_MODE in {{"ONE_CASE", "SMOKE", "FULL"}}
if not EXECUTE:
    print("Execution disabled: no installs, input reads, GPU work or training requested.")
''')
    inputs = ("Attach private datasets `haleyyt/nnu-net-msd-task07-merged-preprocessing-output` and `haleyyt/haleyyt`. No historical baseline notebook output is required for this fresh matched control."
              if modality == "CT" else "Attach private datasets `haleyyt/pansegai-mri-t2-frozen-protocol-v1` and `haleyyt/pansegai-mri-t2-workflow-code-v2`, and notebook output `haleyyt/pansegai-mri-t2-protocol-preprocessing`. The original authority inventory must match SHA256 7584881f8d2550cfd993b8bc53461e8e82f3aa14c53874c1b890363882db9b80; later preprocessing cannot substitute.")
    semantics = "0→0, 1→1, 2→1 (whole pancreas including tumour)" if modality == "CT" else "0→0, 1→1 (source-defined MRI pancreas)"
    md(f"""## 3. Kaggle setup and frozen inputs

{inputs}

Use a fresh private notebook session, **GPU T4 x2**, Internet enabled and no
concurrent allocations without verified quota. A copy on another account
needs its own private-input permissions and quota; neither is assumed here.
Labels stay **{semantics}**. Development-only integrity gates check
membership, metadata and payload bytes; there is no new raw-data preprocessing.
Dependencies are pinned to the existing runtime (nnU-Net 2.8.1,
batchgeneratorsv2 0.3.5, torch 2.10.0); installation time counts toward setup.
Do not run all four full jobs speculatively: each modality's full matched pair
can consume substantial quota. Selection cutoff is 20 October; existing
confirmed experiments and integration should take priority if time is short.
""")
    code('''if EXECUTE:
    import time, os, sys, json, hashlib, subprocess
    from pathlib import Path
    import importlib.metadata as metadata
    NOTEBOOK_STARTED = time.monotonic()
    required = {"nnunetv2": "2.8.1", "batchgeneratorsv2": "0.3.5", "torch": "2.10.0"}
    def installed(name):
        try: return metadata.version(name).split("+")[0]
        except metadata.PackageNotFoundError: return None
    missing = [f"{name}=={value}" for name, value in required.items() if installed(name) != value]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True, timeout=1200)
''')
    md("""## 4. Hash-bound source and input preflight

Original CT/MRI modules are bundled only for audited integrity/timing helpers.
Their E1, E2 and Z trainers/operators are NEVER selected. A new stock-derived
trainer adds the one appearance hook. The exact agreed repository `hd95_mm`
is bundled too; no separate Kaggle evaluator download is needed.
""")
    code(f'''if EXECUTE:
    WORK = Path(f"/kaggle/working/{{MODALITY.lower()}}_appearance_worker_v1")
    if WORK.exists():
        raise ValueError("Use a fresh saved session; preserve previous evidence")
    WORK.mkdir()
    SOURCES = {embedded!r}
    HASHES = {hashes!r}
    for name, source in SOURCES.items():
        if hashlib.sha256(source.encode()).hexdigest() != HASHES[name]:
            raise ValueError("Embedded source mismatch")
        (WORK / name).write_text(source)
    (WORK / "embedded_source_hashes.json").write_text(json.dumps(HASHES, indent=2))
    extra_paths = [str(WORK)]
    if MODALITY == "MRI":
        markers = list(Path("/kaggle/input").rglob("mri_workflow_code.json"))
        if len(markers) != 1:
            raise ValueError("Attach exactly one frozen MRI workflow dataset")
        code_root = markers[0].parent.resolve()
        index = json.loads((code_root / "integrity.json").read_text())
        actual = {{str(p.relative_to(code_root)) for p in code_root.rglob("*") if p.is_file() and p.name != "integrity.json"}}
        if actual != set(index):
            raise ValueError("MRI code inventory mismatch")
        for relative, expected in index.items():
            path = (code_root / relative).resolve()
            if Path(relative).is_absolute() or not path.is_relative_to(code_root):
                raise ValueError("Unsafe package path")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("MRI code checksum mismatch")
        extra_paths += [str(code_root / "scripts"), str(code_root / "src")]
''')
    md("""## 5. Execute only the explicitly selected stage

Default `EXECUTE=False` does nothing. For authorised ONE_CASE or SMOKE, choose one arm,
enable execution and use **Save & Run All** once. Inspect saved version/source
and outputs; do not infer success from a green Quick Save. Do not launch a
duplicate. Failure preserves logs and is not repaired/retried automatically.

Do not turn SMOKE into FULL by changing one word. Use the repository builder
with the exact new smoke contract, independent review and fresh official quota
snapshot. FULL is still execution-disabled when built. A human must explicitly
authorise/enable the intended full run after all gates pass.
""")
    code('''if EXECUTE:
    OUTPUT = Path(f"/kaggle/working/{MODALITY.lower()}_appearance_{EXPERIMENT_ARM.lower()}_{RUN_MODE.lower()}_v1")
    command = [sys.executable, "-u", str(WORK / "appearance_augmentation_runtime.py"),
               "--modality", MODALITY, "--arm", EXPERIMENT_ARM, "--mode", RUN_MODE,
               "--output-root", str(OUTPUT)]
    if RUN_MODE == "FULL":
        for flag, value in [("approval", SMOKE_APPROVAL), ("review", INDEPENDENT_REVIEW), ("quota", EXECUTING_ACCOUNT_QUOTA)]:
            if not value:
                raise ValueError("FULL requires exact reviewed evidence and account quota; rebuild locally")
            path = WORK / (flag + ".json")
            path.write_text(json.dumps(value, allow_nan=False))
            command += ["--" + flag, str(path)]
    command += ["--notebook-setup-seconds", str(time.monotonic() - NOTEBOOK_STARTED)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(extra_paths), PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", MPLBACKEND="Agg", MPLCONFIGDIR="/kaggle/working/mpl_appearance")
    with (WORK / "worker.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                time.sleep(20)
                print("\\n".join((WORK / "worker.log").read_text().splitlines()[-8:]), flush=True)
        except BaseException:
            import signal
            os.killpg(process.pid, signal.SIGTERM)  # Only this notebook's owned worker group.
            raise
    if process.returncode:
        print((WORK / "worker.log").read_text()[-18000:])
        raise RuntimeError("Stage failed; preserve outputs; do not promote or blindly retry")
    contract = json.loads((OUTPUT / "experiment_contract.json").read_text())
    print(json.dumps(contract, indent=2))
    print("Execution evidence only. No generalisation or improvement accepted.")
''')
    md("""## 6. Review checklist and result decision

Inspect `run_intent.json`, `training.log`, all epoch losses/timings, checkpoint
epoch/finite weights/initial hash, `dataloader_scope.json`, training-only QC
panels and augmentation audits; labels/padding must not change. Verify original
input and source hashes. In SMOKE, inspect every one of the three native masks
and NPZ maps, repeat confusion counts and conservative capacity estimate.
Independent review is separate from the runtime's self-check PASS.

FULL requires ≤36,000 seconds per saved run with setup and reserve included;
this is a gate/estimate, not a promise. Full assessment needs BOTH fresh arms,
all held-out cases and matching initial-state hashes. Run the bundled
`appearance_evaluation.py --control CONTROL_OUTPUT --candidate CANDIDATE_OUTPUT
--output FRESH_REVIEW_DIR` after downloading both complete outputs. Locally,
the repository command is `scripts/compare_appearance_runs.py`.

Report per-case and MRI source-level Dice, precision/recall, FP/FN mL, HD95 mm,
empty predictions and lower-tail/new severe failures. HD95 retains infinite
empty-mask failures; they are not silently dropped. Review helped/harmed
overlays before decisions. A paired bootstrap interval describes this fixed
case pool, not unseen-centre generalisation. A positive mean alone is not an
adoption decision. This prototype does not replace the frozen production bundle.
""")
    for i, cell in enumerate(cells):
        cell["id"] = f"{modality.lower()}-appearance-{i:02d}"
    return dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, cells=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=["CT", "MRI", "BOTH"], default="BOTH")
    parser.add_argument("--arm", choices=["CONTROL", "APPEARANCE"], default="CONTROL")
    parser.add_argument("--mode", choices=["ONE_CASE", "SMOKE", "FULL"], default="SMOKE")
    for name in ("approval", "review", "quota"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.mode == "FULL" and args.modality == "BOTH":
        parser.error("FULL evidence is modality-specific: select CT or MRI")
    evidence = [json.loads(p.read_text()) if p else None for p in (args.approval, args.review, args.quota)]
    for modality in NAMES if args.modality == "BOTH" else [args.modality]:
        path = ROOT / "notebooks" / NAMES[modality]
        # Generated notebook JSON is a mechanical build artifact.
        path.write_text(json.dumps(build(modality, args.arm, args.mode, *evidence), indent=1) + "\n")
        print(path)


if __name__ == "__main__":
    main()
