"""Stage auditable E2 Kaggle submissions; FULL requires saved smoke evidence.

This does not launch training. Kaggle's saved-run upload is a separate step.
The source notebook stays unchanged; each submission retains its own config.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_ct_sampling_notebook import ROOT, build


def prepare(mode: str, smoke_contract: Path | None = None):
    notebook = build()
    if mode == "FULL":
        if smoke_contract is None:
            raise ValueError("FULL requires the downloaded and reviewed smoke contract")
        evidence = json.loads(smoke_contract.read_text())
        if (evidence.get("status") != "SMOKE_TRAIN_AND_ONE_CASE_VALIDATION_PASS"
                or not evidence.get("full_runtime_gate_pass")
                or evidence.get("fold") != 2 or evidence.get("arm") != "SAMPLING"):
            raise ValueError("Smoke did not pass the execution/runtime gate for this arm")
        # The runtime independently checks code, inputs, seed, hardware and versions.
        settings = next(c for c in notebook["cells"]
                        if c["cell_type"] == "code" and "RUN_MODE =" in "".join(c["source"]))
        source = "".join(settings["source"]).replace('RUN_MODE = "SMOKE"', 'RUN_MODE = "FULL"')
        source = source.replace('SMOKE_APPROVAL_JSON = ""',
                                "SMOKE_APPROVAL_JSON = " + repr(json.dumps(evidence)))
        compile(source, "full-settings", "exec")
        settings["source"] = source.splitlines(True)
    target = ROOT / "data/kaggle_uploads/ct_sampling_e2/fold2" / mode.lower()
    target.mkdir(parents=True, exist_ok=True)
    name = "05-03_ct_foreground_sampling_fold2_v1.ipynb"
    (target / name).write_text(json.dumps(notebook, indent=1) + "\n")
    metadata = {
        "id": "haleyyt/pansegai-ct-foreground-sampling-e2-fold-2",
        "title": "PanSegAI CT Foreground Sampling E2 Fold 2",
        "code_file": name, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["haleyyt/nnu-net-msd-task07-merged-preprocessing-output", "haleyyt/haleyyt"],
        "kernel_sources": ["haleyyt/pansegai-nnu-net-ct-merge-fold-2-train"],
        "competition_sources": [], "model_sources": [],
    }
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["SMOKE", "FULL"], default="SMOKE")
    parser.add_argument("--smoke-contract", type=Path)
    args = parser.parse_args()
    prepare(args.mode, args.smoke_contract)
