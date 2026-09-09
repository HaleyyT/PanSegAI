"""CLI entry point for the shared PanSegAI NIfTI segmentation evaluator.

EVAL-02 summary: supplying ``--oof-split-manifest`` turns on strict
development-only OOF accounting. The command then refuses missing, duplicate,
wrong-fold, locked-test, and external-case outputs before writing a benchmark.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .evaluator import (
    aggregate_oof_results, evaluate_manifest, load_json, load_target_mapping,
    validate_oof_manifest_membership, write_evaluation_run,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path); parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path); parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True); parser.add_argument("--model-version", default="UNKNOWN"); parser.add_argument("--prediction-run-id", required=True)
    parser.add_argument("--target-config", default="configs/labels/pansegai_targets.json", type=Path); parser.add_argument("--target-name", required=True); parser.add_argument("--target-mapping-version", default="PENDING")
    parser.add_argument("--split-version", required=True); parser.add_argument("--evaluation-config", default="configs/evaluation/evaluation_v1.json", type=Path); parser.add_argument("--checkpoint-id", default=""); parser.add_argument("--git-commit", default="")
    # This is opt-in because the shared evaluator also supports future locked
    # internal and external evaluations, which are not OOF benchmark inputs.
    parser.add_argument("--oof-split-manifest", type=Path, help="Optional split manifest: require exactly one correctly-folded development prediction per case.")
    args = parser.parse_args(); config = load_json(args.evaluation_config)
    with args.manifest.open(newline="") as handle: manifest = list(csv.DictReader(handle))
    provenance = {"model_name": args.model, "model_version": args.model_version, "prediction_run_id": args.prediction_run_id, "target_mapping_version": args.target_mapping_version, "split_version": args.split_version, "evaluation_version": config["evaluation_version"], "checkpoint_id": args.checkpoint_id, "git_commit": args.git_commit}
    split_manifest = None
    if args.oof_split_manifest:
        with args.oof_split_manifest.open(newline="") as handle:
            split_manifest = list(csv.DictReader(handle))
        # This must precede ``evaluate_manifest``: preflight is CSV-only and
        # ensures invalid OOF membership cannot open a locked/external NIfTI.
        validate_oof_manifest_membership(manifest, split_manifest)
    results = evaluate_manifest(manifest, predictions_dir=args.predictions, references_dir=args.ground_truth, mapping=load_target_mapping(args.target_config, args.target_name), provenance=provenance, affine_tolerance=float(config["geometry"]["affine_tolerance"]))
    oof_validation = None
    if split_manifest is not None:
        results, oof_validation = aggregate_oof_results(results, split_manifest)
    stats = config["statistics"]; write_evaluation_run(results, args.output, provenance=provenance, bootstrap_resamples=int(stats["bootstrap_resamples"]), bootstrap_seed=int(stats["bootstrap_seed"]), confidence_level=float(stats["confidence_level"]), oof_validation=oof_validation)
    return 0


if __name__ == "__main__": raise SystemExit(main())
