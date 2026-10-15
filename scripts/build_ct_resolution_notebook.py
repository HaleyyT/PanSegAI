"""Generate the self-contained private CT E1 notebook and submission metadata.

Notebook JSON is a generated artifact; the runtime remains an ordinary readable
Python source file. FULL requires inspected remote SMOKE evidence, never a flag
that silently bypasses training/evaluation checks.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    compile(text, "ct-e1-notebook-cell", "exec")
    return {"cell_type": "code", "metadata": {}, "source": text.splitlines(True),
            "execution_count": None, "outputs": []}


def build(fold=2, mode="SMOKE", smoke_path=None, preview_reviewed=False):
    runtime = (ROOT / "scripts/ct_resolution_runtime.py").read_text()
    digest = hashlib.sha256(runtime.encode()).hexdigest()
    approval = json.loads(Path(smoke_path).read_text()) if smoke_path else None
    if mode == "FULL":
        if (not approval or approval.get("status") != "SMOKE_TRAIN_AND_ONE_CASE_VALIDATION_PASS"
                or approval.get("fold") != fold or approval.get("arm") != "RESOLUTION"
                or approval.get("runtime_sha256") != digest
                or not approval.get("prediction_geometry_and_metrics_verified")
                or not preview_reviewed):
            raise ValueError("FULL requires passing same-code/fold remote evidence and inspected training preview")
    cells = [markdown("""# PanSegAI CT: resolution-robustness experiment E1

## Summary: what this notebook does

Train a new **pancreas–tumour union** nnU-Net candidate while changing only one
training mechanism: bounded, source-aware degradation along the physical coarse
axis. Keep the frozen split, labels, preprocessing, Dice+CE loss, architecture,
patch size, foreground sampling, 100-epoch budget and final-checkpoint rule.

**SMOKE first:** two standard epochs using the real training fold, then predict
**one held-out case**. This is an execution/export test, not proof of accuracy.
**FULL next:** a fresh 100-epoch run and every held-out case in this fold. Never
continue the smoke checkpoint. No locked/internal/external cases are used.

The output includes input/policy/code hashes, training-only augmentation previews,
per-worker application evidence, independent metrics, paired baseline changes,
error-volume trade-off plots and qualitative CT/mask overlays. Completing one
fold does not establish complete OOF or multi-centre improvement.
"""), markdown("""## 1. Why this experiment, and what it cannot prove

The audited development baseline has 223 distinct held-out cases, mean Dice
0.825. Ten of 13 cases below Dice 0.7 are miss-dominant. High-anisotropy cases
average 0.787 versus 0.838 for the rest, with the same direction in all folds.
These are observational associations, not evidence that spacing caused a miss.
Some severe failures have low anisotropy, and over-segmentation also occurs.

The saved default low-resolution transform excludes the coarse array axis;
ordinary Gaussian blur is already present. That is not automatically a bug.
We **add one conservative acquisition simulation**, not remove dummy-2D safeguards,
change all augmentations or assume merging repairs every failure.

Source spacing is passed per training sample, after the registered permutation.
The upper effective spacing is the smaller of training coarse-spacing Q90 and
1.5× the planned coarse spacing. The application probability is 20%, with an
identity path and a guard against further degrading already-coarse cases.
These are predeclared engineering choices, not paper-proven optimal settings.

Image blur/downsample/restore preserves the output grid and label tensor. This
simulates lost acquisition information, not a spatial deformation. It cannot
reconstruct absent anatomy. Policies use training metadata only; existing
shared development planning is retained for baseline comparability, not claimed
to be newly fold-exclusive preprocessing.
"""), markdown("""## 2. Required inputs and scientific controls

Attach the existing **merged CT preprocessing output**, the exact merged frozen
protocol and this fold's historical 100-epoch baseline output. Do not attach MRI,
unmerged preprocessing, locked scans or external data. Enable CUDA and Internet.

The notebook verifies exact audited manifest/preprocessing/plan hashes, 223
development and 56 locked membership records, all 75/74/74 split assignments,
binary 0→0, 1→1, 2→1 semantics, complete Blosc2 arrays and development references.
Read-only source data are reused through a writable metadata shell; lossless
reference compression is allowed only to match evaluator filenames.

The script fails on a used output directory rather than reusing checkpoints.
Package versions, GPU, initial seed and multiprocessing reproducibility limits
are recorded. A future matched CONTROL-arm rerun is supported by the runtime;
historical-baseline comparison alone cannot separate seed variance from E1.
"""), code(f'''# Run the same fold as the existing merged fold-2 analysis by default.
RUN_MODE = {mode!r}
FOLD_TO_TRAIN = {fold}
EXPERIMENT_ARM = "RESOLUTION"
TRAINING_SEED = 20261007
SMOKE_APPROVAL = {approval!r}
TRAINING_PREVIEW_REVIEWED = {preview_reviewed!r}
assert RUN_MODE in {{"SMOKE", "FULL"}}
if RUN_MODE == "FULL":
    assert SMOKE_APPROVAL is not None and TRAINING_PREVIEW_REVIEWED
'''), markdown("""## 3. Install the reviewed runtime dependencies

Pin nnU-Net 2.8.1 and batchgeneratorsv2 0.3.5 for the trainer hooks. Pin Torch
2.10.0 to the original run family; record remaining installed versions rather
than conceal environment differences. No CUDA toolkit compilation is needed.
"""), code('''from pathlib import Path
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version, PackageNotFoundError

required = {"nnunetv2": "2.8.1", "batchgeneratorsv2": "0.3.5", "torch": "2.10.0"}
missing = []
for package, expected in required.items():
    try:
        installed = version(package).split("+")[0]
    except PackageNotFoundError:
        installed = None
    if installed != expected:
        missing.append(f"{package}=={expected}")
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", *missing], check=True, timeout=1200)
print({p: version(p) for p in required})
'''), markdown("""## 4. Execute the embedded, hash-bound implementation

The source is also available as `scripts/ct_resolution_runtime.py` for line-level
review. It runs in a fresh process so installed packages and nnU-Net environment
paths are established before imports. SMOKE validates one held-out case but
keeps all training-fold cases; it does not train and evaluate the same patient.

Two full epochs distinguish compilation warm-up from approximate steady-state
timing. Predict the **same held-out patient twice**, without any intervening
training, to separate cold startup from warm case execution; verify unchanged
confusion counts and Dice. Only one unique held-out case is used. Do not multiply
first-case compilation cost by all patients. The capacity estimate pays startup
once, adds 25% training/50% warm-validation margins, at least one hour validation
reserve and 30 minutes extra headroom. Warm cache and different case sizes remain
limitations. The projection is not a guarantee, and exceeding its gate blocks
FULL. Failures retain logs and checkpoints, never a fabricated PASS.
"""), code(f'''# Generated embedding: source SHA-256 prevents accidental notebook/runtime drift.
RUNTIME_SOURCE = {runtime!r}
assert hashlib.sha256(RUNTIME_SOURCE.encode()).hexdigest() == {digest!r}
worker = Path("/kaggle/working/ct_resolution_runtime.py")
worker.write_text(RUNTIME_SOURCE)
OUTPUT_ROOT = Path(f"/kaggle/working/ct_e1_{{RUN_MODE.lower()}}_fold{{FOLD_TO_TRAIN}}_v1")
command = [sys.executable, "-u", str(worker), "--mode", RUN_MODE,
           "--fold", str(FOLD_TO_TRAIN), "--arm", EXPERIMENT_ARM,
           "--seed", str(TRAINING_SEED), "--output-root", str(OUTPUT_ROOT)]
if RUN_MODE == "FULL":
    approval_path = Path("/kaggle/working/reviewed_ct_e1_smoke.json")
    approval_path.write_text(json.dumps(SMOKE_APPROVAL, indent=2))
    command.extend(["--smoke-approval", str(approval_path)])
    # Fail before expensive training if the historical comparison input is wrong.
    matches = []
    for path in Path("/kaggle/input").rglob(f"fold_{{FOLD_TO_TRAIN}}_run_contract.json"):
        saved = json.loads(path.read_text())
        if (saved.get("frozen_manifest_sha256") == SMOKE_APPROVAL["manifest_sha256"]
                and saved.get("preprocessing_contract_sha256") == SMOKE_APPROVAL["preprocessing_sha256"]
                and saved.get("trainer") == "nnUNetTrainer_100epochs"):
            matches.append((path, saved))
    assert len(matches) == 1, "Attach exactly the same-fold merged historical baseline"
    path, saved = matches[0]
    assert saved["status"] == "PASS" and saved["fold"] == FOLD_TO_TRAIN
    assert saved["planned_training_epochs"] == 100 and saved["locked_internal_case_count_used"] == 0
    validation = path.parent / saved["validation_relative_path"]
    summary_path = validation / "summary.json"
    assert hashlib.sha256(summary_path.read_bytes()).hexdigest() == saved["validation_summary_sha256"]
    expected_cases = set(SMOKE_APPROVAL["split"]["val"])
    masks = list(validation.glob("*.nii")) + list(validation.glob("*.nii.gz"))
    mask_cases = {{p.name.removesuffix(".nii.gz").removesuffix(".nii") for p in masks}}
    assert len(masks) == len(expected_cases) and mask_cases == expected_cases
    assert saved["validation_case_count"] == len(expected_cases)
    Path("/kaggle/working/reviewed_historical_baseline.json").write_text(json.dumps(saved, indent=2))
    print("Historical baseline preflight PASS:", len(expected_cases), "matched held-out cases", flush=True)
process = subprocess.Popen(command)
last_progress = None
while process.poll() is None:
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        # Surface training progress in Kaggle Logs without changing the trainer.
        log = OUTPUT_ROOT / "training.log"
        if log.exists():
            progress = "\\n".join(log.read_text().splitlines()[-6:])
            if progress != last_progress:
                print(progress, flush=True)
                last_progress = progress
if process.returncode:
    raise subprocess.CalledProcessError(process.returncode, command)
'''), markdown("""## 5. Verify success from evidence, not a green notebook tick

The contract is written only after checkpoint epoch/trainer verification, exact
held-out prediction membership, binary labels, original-reference affine/shape
checks, independent TP/FP/FN and Dice recomputation, and evidence of actual
augmentation application. A two-epoch smoke Dice is not an accuracy threshold.
"""), code('''contract = json.loads((OUTPUT_ROOT / "experiment_contract.json").read_text())
expected = "SMOKE_TRAIN_AND_ONE_CASE_VALIDATION_PASS" if RUN_MODE == "SMOKE" else "FULL_FOLD_TRAIN_AND_VALIDATION_PASS"
assert contract["status"] == expected
assert contract["fold"] == FOLD_TO_TRAIN and contract["locked_cases_used"] == 0
assert contract["prediction_geometry_and_metrics_verified"]
assert len(contract["validated_cases"]) == (1 if RUN_MODE == "SMOKE" else len(contract["split"]["val"]))
print(json.dumps(contract, indent=2))
'''), markdown("""## 6. Visual QA: inspect before promoting the experiment

The forced training preview shows original/degraded normalised CT, unchanged
foreground contours and the difference image in all three array planes. This
is technical QA—not a claim of expert clinical approval or original-HU fidelity.

FULL additionally shows baseline/candidate scatter, all-case Dice changes,
FP-versus-FN volume trade-offs, physical-spacing trends and selected error
overlays. Red is missed reference, yellow extra prediction, green overlap.
Overlay masks are categorically mapped to the preprocessed CT grid; numerical
metrics remain on the original reference grid. Check regressions as carefully
as gains, and inspect full volumes before anatomical causal explanations.
"""), code('''from IPython.display import Image, Markdown, display
display(Image(filename=str(OUTPUT_ROOT / "training_augmentation_preview.png")))
if RUN_MODE == "FULL":
    display(Image(filename=str(OUTPUT_ROOT / "paired_performance_and_tradeoffs.png")))
    display(Markdown((OUTPUT_ROOT / "Result_Interpretation.md").read_text()))
    for path in sorted((OUTPUT_ROOT / "error_overlays").glob("*.png")):
        display(Image(filename=str(path)))
'''), markdown("""## 7. How to interpret a meaningful improvement

Inspect `paired_case_changes.csv` and `paired_comparison_summary.json` alongside
mean/median Dice, recall, FP/FN mL, low-tail counts and newly harmed cases. Seek
fewer severe misses without a substantial precision/ordinary-case penalty.
The conditional paired bootstrap measures case variability for these fitted
models—not retraining/centre variability or correction for development tuning.

One fold can establish feasibility, not a robust winner. Repeat the frozen
procedure on folds 0 and 1, assess matched CONTROL training seeds where feasible,
and report all 223 OOF cases before selecting a final candidate. Never ensemble
all three models on development patients and call the result held-out OOF.

Only after freezing the candidate may compatible untouched locked/external
data establish generalisation. Dataset name or random MSD folds are not centre
identity. Harmonise label semantics and verify duplicates, modality, units,
geometry and acquisition metadata without consuming test evidence for tuning.

No automatic clinical acceptance or guaranteed score is claimed by this code.
"""), code('''if RUN_MODE == "FULL":
    comparison = json.loads((OUTPUT_ROOT / "paired_comparison_summary.json").read_text())
    print("PAIRED DEVELOPMENT COMPARISON (not independent-centre proof)")
    print(json.dumps(comparison, indent=2))
    # Complete lower-tail/median checks supplement the runtime's paired report.
    import csv
    import numpy as np
    import matplotlib.pyplot as plt
    with (OUTPUT_ROOT / "paired_case_changes.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    details = {}
    for label in ("baseline", "candidate"):
        dice = np.array([float(r[f"{label}_dice"]) for r in rows])
        recall = np.array([float(r[f"{label}_recall"]) for r in rows])
        precision = np.array([float(r[f"{label}_precision"]) for r in rows])
        details[label] = {"median_dice": float(np.median(dice)),
                          "dice_below_05": int((dice < .5).sum()),
                          "dice_below_07": int((dice < .7).sum()),
                          "recall_below_05": int((recall < .5).sum()),
                          "precision_below_06": int((precision < .6).sum())}
    (OUTPUT_ROOT / "lower_tail_and_median_summary.json").write_text(json.dumps(details, indent=2))
    print("Reliability flags (review thresholds, NOT clinical acceptance standards):")
    print(json.dumps(details, indent=2))
    fig, ax = plt.subplots(figsize=(8, 5))
    names = ["dice_below_05", "dice_below_07", "recall_below_05", "precision_below_06"]
    positions = np.arange(len(names))
    ax.bar(positions - .18, [details["baseline"][k] for k in names], .36, label="Baseline")
    ax.bar(positions + .18, [details["candidate"][k] for k in names], .36, label="Candidate")
    ax.set_xticks(positions, ["Dice <0.5", "Dice <0.7", "Recall <0.5", "Precision <0.6"])
    ax.set_ylabel("Held-out cases (lower is better)"); ax.legend()
    ax.set_title("Mean gains must not conceal new reliability failures")
    fig.tight_layout(); fig.savefig(OUTPUT_ROOT / "lower_tail_comparison.png", dpi=160)
    display(Image(filename=str(OUTPUT_ROOT / "lower_tail_comparison.png")))
    plt.close(fig)
    # Save a result-specific discussion, not just static instructions or a score.
    lines = ["# Candidate result analysis: development evidence only", "",
             "## 1. Summary", "",
             f"Mean Dice: {comparison['baseline_mean_dice']:.4f} → {comparison['candidate_mean_dice']:.4f}; "
             f"paired change {comparison['mean_paired_dice_change']:+.4f}.",
             f"Improved: {comparison['improved']}; regressed: {comparison['regressed']}; total: {comparison['cases']}.",
             "This is one development fold versus a historical baseline, not independent-centre efficacy.", "",
             "## 2. Reliability, not only the average", "",
             "| Measure | Baseline | Candidate |", "| :-- | --: | --: |"]
    for key in ("median_dice", *names):
        lines.append(f"| {key} | {details['baseline'][key]:.4f} | {details['candidate'][key]:.4f} |")
    lines.extend(["", "These are review flags, not clinical acceptance thresholds.", "",
                  "## 3. Coverage versus excess-foreground trade-offs", "",
                  f"Mean recall change: {100*comparison['mean_recall_change']:+.2f} percentage points; "
                  f"missed-volume change: {comparison['mean_fn_ml_change']:+.2f} mL; "
                  f"extra-volume change: {comparison['mean_fp_ml_change']:+.2f} mL.",
                  "Lower FN is useful only alongside acceptable FP and typical-case performance. "
                  "Net volume error can hide simultaneous omission and excess.", "",
                  "## 4. Acquisition hypothesis", "",
                  f"High-anisotropy group size: {comparison['high_anisotropy_cases']}.",
                  f"Its paired mean Dice change: {comparison['high_anisotropy_mean_dice_change']}; "
                  f"remaining cases: {comparison['other_cases_mean_dice_change']}.",
                  "The cutoff was selected in previous development analysis. It is not a centre label "
                  "or causal test; inspect physical spacing separately in the plot.", "",
                  "## 5. Regression review priorities", "",
                  "| Case | Dice change | Recall change | FP change (mL) | FN change (mL) |",
                  "| :-- | --: | --: | --: | --: |"])
    for row in sorted(rows, key=lambda r: float(r["delta_dice"]))[:5]:
        lines.append(f"| {row['case_id']} | {float(row['delta_dice']):+.4f} | "
                     f"{float(row['delta_recall']):+.4f} | {float(row['delta_fp_ml']):+.2f} | {float(row['delta_fn_ml']):+.2f} |")
    lines.extend(["", "Inspect these full volumes and the automatically selected overlays. "
                  "Scores alone cannot identify head/tail/tumour anatomy or the cause of an error.", "",
                  "## 6. Uncertainty and attribution", "",
                  f"Conditional paired case-bootstrap interval: {comparison['conditional_case_bootstrap_interval']}.",
                  "This conditions on the fitted models. Historical seed, package/worker differences, "
                  "retraining variability and repeated development selection remain limitations.", "",
                  "## 7. Decision and next evidence", "",
                  "Do not accept automatically. Review whether severe misses improve without "
                  "unacceptable regressions or precision loss; compare matched CONTROL seeds and "
                  "complete the other held-out folds. Freeze the procedure before compatible untouched "
                  "external evaluation. No multi-centre improvement is established by this run alone.", "",
                  "## 8. Direct evidence", "",
                  "- [All paired cases](paired_case_changes.csv)",
                  "- [Comparison summary](paired_comparison_summary.json)",
                  "- [Lower-tail and median counts](lower_tail_and_median_summary.json)",
                  "- [Paired performance and error trade-offs](paired_performance_and_tradeoffs.png)",
                  "- [Reliability comparison](lower_tail_comparison.png)",
                  "- [Qualitative error overlays](error_overlays/)"])
    report = OUTPUT_ROOT / "Candidate_Result_Analysis.md"
    report.write_text("\\n".join(lines) + "\\n")
    display(Markdown(report.read_text()))
else:
    print("Smoke establishes execution only. Inspect its training preview before FULL.")
    print("Conservative full projection (hours):", contract["projected_full_seconds_conservative"] / 3600)
'''), markdown("""## 8. Research support and limits

- [nnU-Net Revisited, MICCAI 2024](https://papers.miccai.org/miccai-2024/562-Paper2847.html): rigorous recipe/compute comparisons before architecture claims.
- [Li, Chen & Qian, JBHI 2023](https://pubmed.ncbi.nlm.nih.gov/36121942/): pancreas-specific coverage/style-generalisation motivation; not our exact resolution policy or tumour-union target.
- [Panda et al., Medical Physics 2021](https://pubmed.ncbi.nlm.nih.gov/33595105/): independent pancreas acquisition/external evaluation evidence; pathology was excluded, limiting transfer to our task.
- [Ouyang et al., TMI 2023](https://pubmed.ncbi.nlm.nih.gov/36417741/): appearance intervention motivation in other tasks; not proof of this CT policy.
- [nnU-Net extension documentation](https://github.com/MIC-DKFZ/nnUNet/blob/v2.8.1/documentation/extending_nnunet.md): custom trainers for controlled augmentation changes.

These are primary sources. Multiple motivating studies are not multiple
replications of our exact intervention. E1 efficacy must come from our measured
paired outcomes and subsequent independent compatible evaluation.
""")]
    # Keep the launcher readable. The complete source is expandable separately
    # instead of one enormous repr-escaped line obscuring notebook instructions.
    embedding_index = next(i for i,c in enumerate(cells) if c["cell_type"] == "code"
                           and "RUNTIME_SOURCE =" in "".join(c["source"]))
    previous = "".join(cells[embedding_index]["source"])
    if "'''" in runtime:
        raise ValueError("Runtime conflicts with the readable source delimiter")
    embedded = code("# Expand this cell for the full reviewed implementation.\n"
                    + "RUNTIME_SOURCE = r'''" + runtime + "'''\n"
                    + f"assert hashlib.sha256(RUNTIME_SOURCE.encode()).hexdigest() == {digest!r}\n")
    embedded["metadata"] = {"jupyter": {"source_hidden": True}, "tags": ["reviewable-embedded-runtime"]}
    launcher = code("# Run a fresh, isolated process; never resume the smoke weights.\nworker = Path"
                    + previous.split("worker = Path",1)[1])
    cells[embedding_index:embedding_index+1] = [embedded,launcher]
    for i, cell in enumerate(cells): cell["id"] = f"ct-e1-{i:02d}"
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
                             "language_info": {"name": "python"},
                             "pansegai": {"mode": mode, "fold": fold, "runtime_sha256": digest}}}
    name = f"05-02_ct_resolution_robustness_fold{fold}_v1.ipynb"
    destination = ROOT / "data/kaggle_uploads/ct_resolution_e1" / f"fold{fold}" / mode.lower()
    destination.mkdir(parents=True, exist_ok=True)
    for path in (destination/name, ROOT/"notebooks"/name):
        path.write_text(json.dumps(notebook,indent=1)+"\n")
    metadata = {"id": f"haleyyt/pansegai-ct-resolution-e1-fold-{fold}",
                "title": f"PanSegAI CT Resolution E1 Fold {fold}", "code_file": name,
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
                "dataset_sources": ["haleyyt/nnu-net-msd-task07-merged-preprocessing-output", "haleyyt/haleyyt"],
                "kernel_sources": [f"haleyyt/pansegai-nnu-net-ct-merge-fold-{fold}-train"],
                "competition_sources": [], "model_sources": []}
    (destination/"kernel-metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold",type=int,choices=[0,1,2],default=2)
    parser.add_argument("--mode",choices=["SMOKE","FULL"],default="SMOKE")
    parser.add_argument("--smoke-contract",type=Path)
    parser.add_argument("--preview-reviewed",action="store_true")
    args=parser.parse_args()
    print(build(args.fold,args.mode,args.smoke_contract,args.preview_reviewed))
