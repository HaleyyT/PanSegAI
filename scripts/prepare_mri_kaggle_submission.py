"""Prepare private Kaggle notebook versions without editing frozen inputs.

Submit smoke first. Only after its smoke_contract.json passes should the full
version be submitted to the same notebook. Full uses the original notebook.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLUG = "haleyyt/pansegai-mri-t2-protocol-preprocessing"
INPUTS = [
    "haleyyt/pansegai-mri-t2-frozen-protocol-v1",
    "haleyyt/pansegai-mri-t2-development-source-v1",
    "haleyyt/pansegai-mri-t2-source-fingerprints-v1",
    "haleyyt/pansegai-mri-t2-workflow-code-v2",
]
SMOKE = '''# One-case technical pilot; NEVER a formal training artifact.
import importlib.util, os
spec = importlib.util.spec_from_file_location("mri_runtime", CODE_ROOT / "scripts/run_mri_approved_kaggle.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
protocol, policy, dev, target = runtime.protocol_context(INPUT_ROOT)
source = runtime.unique(INPUT_ROOT, "mri_source_scope.json").parent
paths = runtime.resolve_portable_source(source, dev)
scope = json.loads((source / "mri_source_scope.json").read_text())
assert scope["status"] == "FROZEN_DEVELOPMENT_ONLY"
assert set(scope["case_ids"]) == {r["source_case_id"] for r in dev}
assert scope["protocol_manifest_sha256"] == runtime.file_hash(protocol / "manifest.csv")
fingerprints = runtime.unique(INPUT_ROOT, "source_fingerprints.csv").parent
runtime.verify_seal(fingerprints)
lookup = {r["case_id"]: r for r in runtime.read_rows(fingerprints / "source_fingerprints.csv")}
row = dict(sorted(dev, key=lambda r: r["source_case_id"])[0])
fingerprint = lookup[row["source_case_id"]]
for kind, field in (("image", "source_image_path"), ("mask", "source_mask_path")):
    assert row[field] == fingerprint[f"{kind}_archive_member"]
    path = paths[row[field]]
    runtime.source_matches(path, fingerprint, kind)
    row[field] = str(path)
    row[f"source_{kind}_sha256"] = runtime.file_hash(path)
OUTPUT_ROOT = Path("/kaggle/working/mri_one_case_smoke")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
geometry = runtime.load_geometry_policy(protocol / "geometry_policy.json", "FORMAL")
result = runtime.build_nnunet_derivative([row], target, OUTPUT_ROOT / "nnUNet_raw", 901,
                                        "SMOKE", geometry_policy=geometry)
dataset = Path(result["dataset_dir"])
env = dict(os.environ, nnUNet_raw=str(OUTPUT_ROOT / "nnUNet_raw"),
           nnUNet_preprocessed=str(OUTPUT_ROOT / "nnUNet_preprocessed"),
           nnUNet_results=str(OUTPUT_ROOT / "nnUNet_results"), OMP_NUM_THREADS="2", MPLBACKEND="Agg")
runtime.run_command(["nnUNetv2_plan_and_preprocess", "-d", "901", "--verify_dataset_integrity",
                     "-c", policy["configuration"], "-np", "1", "-npfp", "1"],
                    OUTPUT_ROOT / "preprocessing.log", env, 3600)
preprocessed = OUTPUT_ROOT / "nnUNet_preprocessed" / dataset.name
plan = json.loads((preprocessed / "nnUNetPlans.json").read_text())
config = plan["configurations"][policy["configuration"]]
assert config["normalization_schemes"] == ["ZScoreNormalization"]
data = preprocessed / config["data_identifier"]
expected = {row["source_case_id"]}
assert {p.stem for p in data.glob("*.pkl")} == expected
runtime.verify_preprocessed_arrays(data, dataset, expected, config, OUTPUT_ROOT)
runtime.write_json(OUTPUT_ROOT / "smoke_contract.json", {
    "status": "SMOKE_PREPROCESSING_COMPLETE", "case_ids": sorted(expected),
    "formal_training_ready": False, "nnunet_version": policy["nnunet_version"],
    "normalization_schemes": config["normalization_schemes"],
    "protocol_manifest_sha256": runtime.file_hash(protocol / "manifest.csv"),
    "note": "Single-case technical pilot only. Full cohort must be planned afresh."})
'''

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full"])
    args = parser.parse_args()
    notebook = json.loads((ROOT / "notebooks/04-03_mri_protocol_preprocess_v1.ipynb").read_text())
    # Bind this submitted version to the corrected code, not just its filename.
    code_hash = hashlib.sha256((ROOT / "src/pansegai/data/mri_nnunet_preprocessing.py").read_bytes()).hexdigest()
    notebook["cells"][2]["source"].append(
        '\nassert hashlib.sha256((CODE_ROOT / "src/pansegai/data/mri_nnunet_preprocessing.py").read_bytes()).hexdigest() == '
        + repr(code_hash) + ', "Attach the corrected workflow code dataset version 2"\n')
    if args.mode == "smoke":
        notebook["cells"][0]["source"] = [
            "# PanSegAI MRI T2 — ONE-CASE SMOKE TEST\n",
            "Private technical preprocessing pilot. All four governed inputs are attached. "
            "This is not formal training data; full-cohort planning will run separately after success.\n",
        ]
        notebook["cells"][3]["source"] = SMOKE.splitlines(keepends=True)
        notebook["cells"][4]["source"] = [
            'contract = json.loads((OUTPUT_ROOT / "smoke_contract.json").read_text())\n',
            'assert contract["status"] == "SMOKE_PREPROCESSING_COMPLETE"\n',
            'assert len(contract["case_ids"]) == 1 and not contract["formal_training_ready"]\n',
            'print(json.dumps(contract, indent=2))\n',
        ]
        notebook["cells"][5]["source"] = [
            "## Next step\nAfter checking this one-case result, submit the original full "
            "preprocessing notebook. Do not attach this smoke output to training.\n"
        ]
    for index, cell in enumerate(notebook["cells"]):
        cell["id"] = f"mri-preprocessing-{index}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "notebook_cell", "exec")
            cell["execution_count"] = None
            cell["outputs"] = []
    output = ROOT / "data/kaggle_uploads/mri_notebook_submission" / args.mode
    output.mkdir(parents=True, exist_ok=True)
    (output / "preprocessing.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
    metadata = {
        "id": SLUG, "title": "PanSegAI MRI T2 Protocol Preprocessing",
        "code_file": "preprocessing.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": INPUTS,
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(output)

if __name__ == "__main__":
    main()
