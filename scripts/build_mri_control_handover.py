"""Prepare the existing MRI matched control without changing scientific code.

The output is a separate notebook, never an overwrite of the Z candidate.
SMOKE must be executed and independently verified before generating FULL.
Generating FULL is not permission to execute it: the requested handover is
Quick Save only, followed by a human's separate Save & Run All action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import build_mri_z_notebook as original

NAME = "05-05_mri_matched_control_fold2_v1.ipynb"
ROOT = Path(__file__).resolve().parents[1]


def build(mode="SMOKE", approval=None, available_gpu_hours=None):
    # Reuse the exact reviewed trainer/operator/evaluator. CONTROL logs the
    # same independent operator draws but never applies Z degradation.
    notebook = original.build(mode, "CONTROL", approval, available_gpu_hours)
    introduction = """# PanSegAI MRI: matched-control verification and manual handover

## Summary: why we run this

The completed Z-acquisition candidate achieved mean Dice 0.8285 on the same
100 held-out cases where the historical fold-2 baseline achieved 0.8329.
This is not an overall improvement. Historical training is not a same-seed
control, so the change cannot yet be attributed to Z augmentation alone.

This notebook supplies the missing fresh CONTROL: same seed 20261008, frozen
fold 2, 200 training cases, architecture, workers, loss, 100-epoch full budget,
final checkpoint, inference and evaluator as the completed candidate. The
single difference is that the Z operator is disabled. No bias-field transform,
source-balanced sampler, new loss or label correction is combined here.

This control is an experimental reference, NOT a new improvement method.
Ansh's reported source-balanced sampling experiment should be reviewed
separately rather than duplicated. A smooth bias-field experiment remains a
later hypothesis requiring training-image evidence and its own matched test.

## Technical smoke is not model performance

SMOKE trains five epochs on all 200 frozen training cases. It includes the
requested one-case end-to-end check plus two geometry-selected workload probes,
each inferred twice. This avoids projecting all 100 cases from one small scan.
Verify finite losses, final epoch, label identity 0→0/1→1, original-grid masks,
normalised probabilities, unchanged repeat counts and zero applied Z operators.
Only an independently reviewed CONTROL smoke can authorise CONTROL FULL.
Do not reuse the candidate's smoke JSON or smoke checkpoint.

## FULL preparation versus execution

After a verified smoke and a conservative projection ≤10 hours, FULL is
prepared for a separate Quick Save: 100 fresh epochs on 200 training cases,
evaluation of all 100 held-out fold-2 cases, unchanged frozen inputs/settings.
Quick Save does not train. The human running the copied notebook must verify
private input access, T4 hardware, pinned environment, Internet and own quota.
No locked/external data or other folds are opened.

## What conclusions can follow

Use the same evaluator for both fresh arms; historical HD95 used a different
aggregation convention and is not directly comparable. Check initial-weight
hashes, input/source hashes, case identity, centre means, lower-tail Dice,
recall/precision, FP/FN volumes and severe failures. Report negative results.
Asynchronous GPU/worker nondeterminism remains; one seed and one repeatedly
inspected fold do not establish causal certainty or unseen-centre performance.

The existing paired analysis uses centre-stratified case bootstrap intervals
and fixed benefit/no-harm safeguards. The locked set stays closed. Actual
unseen-centre evaluation requires separately approved centre-excluded planning.

## Research and traceable evidence

[nnU-Net Revisited](https://arxiv.org/abs/2404.09556) stresses adequate baselines
and resource-aware validation; it does not promise an improvement here.
Local evidence: `docs/private/PanSegAI_CT_MRI_Generalisation_Evidence_Review_2026-10-11.md`
and the independently verified Version 3 Z candidate in
`data/kaggle_uploads/mri_z_acquisition/fold2/z_acquisition/`.
"""
    notebook["cells"].insert(0, dict(cell_type="markdown", metadata={},
                                  id="mri-control-summary", source=introduction.splitlines(True)))
    return notebook


def stage(mode="SMOKE", approval=None, available_gpu_hours=None):
    target = ROOT / "data/kaggle_uploads/mri_z_acquisition/fold2/control" / mode.lower()
    target.mkdir(parents=True, exist_ok=True)
    notebook = build(mode, approval, available_gpu_hours)
    source = json.dumps(notebook, indent=1) + "\n"
    (target / NAME).write_text(source)
    metadata = dict(id="haleyyt/pansegai-mri-z-matched-control-fold-2",
                    title="PanSegAI MRI Z Matched Control Fold 2", code_file=NAME,
                    language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=True, enable_tpu=False, enable_internet=True,
                    machine_shape="NvidiaTeslaT4",
                    docker_image="gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f",
                    dataset_sources=["haleyyt/pansegai-mri-t2-frozen-protocol-v1",
                                     "haleyyt/pansegai-mri-t2-workflow-code-v2"],
                    kernel_sources=["haleyyt/pansegai-mri-t2-protocol-preprocessing"],
                    competition_sources=[], model_sources=[])
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (ROOT / "notebooks" / NAME).write_text(source)
    (target / "preparation_record.json").write_text(json.dumps(dict(
        mode=mode, arm="CONTROL", fold=2, seed=20261008,
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        training_requested=False, full_execution_authorised=False,
        purpose="Fresh matched reference; not a new improvement claim"), indent=2) + "\n")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["SMOKE", "FULL"], default="SMOKE")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--available-gpu-hours", type=float)
    args = parser.parse_args()
    print(stage(args.mode, json.loads(args.approval.read_text()) if args.approval else None,
                args.available_gpu_hours))
