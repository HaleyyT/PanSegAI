"""Stage private Kaggle smoke/full versions; full submission requires smoke review."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full"])
    mode = parser.parse_args().mode
    notebook = json.loads((ROOT / "notebooks/04-07_mri_totalsegmentator_protocol_inference_v1.ipynb").read_text())
    if mode == "full":
        cell = notebook["cells"][1]
        cell["source"] = "".join(cell["source"]).replace('RUN_SCOPE = "SMOKE"', 'RUN_SCOPE = "FROZEN_DEVELOPMENT"').splitlines(keepends=True)
    output = ROOT / "data/kaggle_uploads/mri_totalseg_submission" / mode
    output.mkdir(parents=True, exist_ok=True)
    (output / "inference.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
    metadata = {
        "id": "haleyyt/pansegai-mri-t2-totalsegmentator-inference",
        "title": "PanSegAI MRI T2 TotalSegmentator Inference",
        "code_file": "inference.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": ["haleyyt/pansegai-mri-t2-frozen-protocol-v1",
                            "haleyyt/pansegai-mri-t2-source-fingerprints-v1",
                            "haleyyt/pansegai-mri-t2-development-source-v1"],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(output)

if __name__ == "__main__": main()
