#!/usr/bin/env python3
"""Real four-case nnU-Net CPU integration check, NOT formal cohort preprocessing.

Use only a fresh verification directory. This samples frozen development cases
from four centres; it does not refreeze assignments or create a training input.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pansegai.data.mri_governed_workflow import write_json
from pansegai.data.mri_nnunet_preprocessing import (
    build_nnunet_derivative, load_frozen_manifest, load_geometry_policy, load_target_mapping,
)
from run_mri_approved_kaggle import run_command, verify_preprocessed_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.output_root.exists():
        raise ValueError("Use a fresh verification output directory")
    protocol = args.packages / "pansegai_mri_t2_frozen_protocol_v1"
    source = args.packages / "pansegai_mri_t2_development_source_v1"
    target = load_target_mapping(protocol / "target_mapping.json", "FORMAL")
    geometry = load_geometry_policy(protocol / "geometry_policy.json", "FORMAL")
    rows = load_frozen_manifest(protocol / "manifest.csv", target["target_version"], geometry["geometry_policy_version"])
    selected, seen = [], set()
    for row in rows:
        if row["canonical_centre"] in seen:
            continue
        seen.add(row["canonical_centre"])
        selected.append({**row, "source_image_path": str((source / row["source_image_path"]).resolve()),
                         "source_mask_path": str((source / row["source_mask_path"]).resolve())})
        if len(selected) == 4:
            break
    args.output_root.mkdir(parents=True)
    output = args.output_root.resolve()
    result = build_nnunet_derivative(selected, target, output / "nnUNet_raw", 903, "FORMAL", geometry_policy=geometry)
    dataset = Path(result["dataset_dir"])
    # Explicitly relabel sample derivative evidence: it must never be mistaken
    # for the full formal DEVELOPMENT artifact expected by the training notebook.
    membership = dataset / "membership_verification_v2.json"
    write_json(membership, {**json.loads(membership.read_text()), "formal_state": "TECHNICAL_INTEGRATION_SAMPLE_NOT_TRAINING_ARTIFACT"})
    env = dict(os.environ, nnUNet_raw=str(output / "nnUNet_raw"),
               nnUNet_preprocessed=str(output / "nnUNet_preprocessed"), nnUNet_results=str(output / "nnUNet_results"),
               OMP_NUM_THREADS="2", MPLBACKEND="Agg")
    launcher = str(Path(sys.executable).parent / "nnUNetv2_plan_and_preprocess")
    run_command([launcher, "-d", "903", "--verify_dataset_integrity", "-c", "3d_fullres", "-np", "1", "-npfp", "1"],
                output / "preprocessing.log", env, 1800)
    preprocessed = output / "nnUNet_preprocessed" / dataset.name
    plan = json.loads((preprocessed / "nnUNetPlans.json").read_text())
    config = plan["configurations"]["3d_fullres"]
    assert config["normalization_schemes"] == ["ZScoreNormalization"]
    verify_preprocessed_arrays(preprocessed / config["data_identifier"], dataset,
                               {r["derived_case_id"] for r in selected}, config, output)
    write_json(output / "verification.json", {"status": "REAL_NNUNET_PREPROCESSING_SAMPLE_PASS",
               "case_ids": [r["source_case_id"] for r in selected], "case_count": len(selected),
               "spacing": config["spacing"], "full_cohort_preprocessed": False, "training_run": False})


if __name__ == "__main__":
    main()
