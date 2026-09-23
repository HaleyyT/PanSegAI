#!/usr/bin/env python3
"""Build the Kaggle GPU notebook for one live fold-2 target-comparison demo.

The generated notebook is deliberately CLI-first. It invokes the same
``pansegai infer`` command a client can be shown, then embeds the produced
multi-slice evidence in the notebook. No web-server process is required.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "09-10_kaggle_fold2_live_demo.ipynb"


def markdown(text: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip() + "\n"}


def code(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(text).strip() + "\n",
    }


def build() -> None:
    notebook: dict[str, object] = {"nbformat": 4, "nbformat_minor": 5, "cells": []}
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "pansegai": {"purpose": "live_fold2_development_demo", "requires_gpu": True},
    }
    notebook["cells"] = [
        markdown(
            """
            # PanSegAI — live fold-2 target-comparison demo

            This Kaggle GPU notebook runs a **fresh nnU-Net inference** on one
            development case that was held out from fold 2 training. It then
            shows five axial overlays plus coronal and sagittal views.

            It supports either target definition, one at a time:

            | Choice | Mapping | What is shown |
            |---|---|---|
            | `merged` | `0→0, 1→1, 2→1` | one pancreas-plus-tumour-union foreground |
            | `unmerged` | `0→0, 1→1, 2→2` | pancreas and tumour as separate labels |

            **Evidence boundary:** this is a single fold-2 development
            demonstration, not completed three-fold OOF, locked-test,
            external-generalisation, or clinical-validation evidence.
            """
        ),
        markdown(
            """
            ## Kaggle setup

            Enable **GPU** and attach exactly these inputs before running:

            1. The code-only archive `pansegai_fold2_demo_code_v1.zip`.
            2. The canonical MSD Task07 source with `imagesTr/` and `labelsTr/`.
            3. The downloaded **merged or unmerged fold-2 model** directory.
            4. The matching frozen protocol directory containing `manifest.csv`.

            The notebook discovers the attachments by their contracts instead
            of hard-coded Kaggle dataset slugs. It stops safely if anything is
            ambiguous or mismatched.
            """
        ),
        code(
            """
            # Change only this value to run the other target definition.
            TARGET_CHOICE = "merged"  # "merged" or "unmerged"
            CASE_ID = "pancreas_004"  # verified fold-2 validation case; selected before rerunning inference

            from pathlib import Path

            INPUT_ROOT = Path("/kaggle/input")
            WORK_ROOT = Path("/kaggle/working/pansegai_live_demo")
            WORK_ROOT.mkdir(parents=True, exist_ok=True)
            assert TARGET_CHOICE in {"merged", "unmerged"}
            print(f"Target choice: {TARGET_CHOICE}; case: {CASE_ID}")
            """
        ),
        code(
            """
            # Extract the code-only archive, then install the exact checked-out demo code.
            import subprocess
            import sys
            import zipfile

            code_archives = list(INPUT_ROOT.rglob("pansegai_fold2_demo_code_v1.zip"))
            if len(code_archives) != 1:
                raise RuntimeError(
                    "Attach exactly one pansegai_fold2_demo_code_v1.zip input. "
                    f"Found: {code_archives}"
                )
            PROJECT_ROOT = WORK_ROOT / "code"
            with zipfile.ZipFile(code_archives[0]) as archive:
                archive.extractall(PROJECT_ROOT)
            if not (PROJECT_ROOT / "pyproject.toml").is_file() or not (PROJECT_ROOT / "src" / "pansegai").is_dir():
                raise RuntimeError("The attached code archive does not contain the expected PanSegAI package.")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{PROJECT_ROOT}[nnunet]"], check=True)

            import torch
            assert torch.cuda.is_available(), "Enable a Kaggle GPU before running live nnU-Net inference."
            print("Project:", PROJECT_ROOT)
            print("PyTorch:", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
            """
        ),
        code(
            """
            # Discover exactly one model contract and exactly one matching protocol manifest.
            import csv
            import json

            expected_target = {
                "merged": "pansegai_pancreas_tumour_union_ct_v1",
                "unmerged": "msd_task07_multiclass_ct_v1",
            }[TARGET_CHOICE]

            candidates = []
            for contract_path in INPUT_ROOT.rglob("fold_2_run_contract.json"):
                contract = json.loads(contract_path.read_text())
                if contract.get("target_mapping_version") == expected_target:
                    candidates.append((contract_path.parent, contract))
            if len(candidates) != 1:
                raise RuntimeError(f"Attach exactly one {expected_target} fold-2 model; found {[str(item[0]) for item in candidates]}")
            MODEL_BUNDLE, CONTRACT = candidates[0]
            if CONTRACT.get("status") != "PASS" or CONTRACT.get("run_scope") != "FROZEN_DEVELOPMENT_OOF_FOLD":
                raise RuntimeError("Model contract is not a passed frozen-development fold run.")

            protocol_candidates = []
            for manifest in INPUT_ROOT.rglob("manifest.csv"):
                with manifest.open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                if rows and {row.get("target_mapping_version") for row in rows} == {expected_target}:
                    protocol_candidates.append(manifest)
            if len(protocol_candidates) != 1:
                raise RuntimeError(f"Attach exactly one matching protocol manifest; found {[str(path) for path in protocol_candidates]}")
            PROTOCOL_MANIFEST = protocol_candidates[0]
            print("Model:", MODEL_BUNDLE)
            print("Protocol:", PROTOCOL_MANIFEST)
            print("Mapping:", CONTRACT["target_mapping"])
            """
        ),
        code(
            """
            # Locate the canonical raw CT and raw reference label. Do not use a locked-test scan.
            image_matches = list(INPUT_ROOT.rglob(f"imagesTr/{CASE_ID}.nii.gz"))
            label_matches = list(INPUT_ROOT.rglob(f"labelsTr/{CASE_ID}.nii.gz"))
            if len(image_matches) != 1 or len(label_matches) != 1:
                raise RuntimeError(
                    "Attach one canonical MSD source. Expected exactly one image and one label for "
                    f"{CASE_ID}; got images={image_matches}, labels={label_matches}"
                )
            IMAGE_PATH, REFERENCE_PATH = image_matches[0], label_matches[0]
            print("Input CT:", IMAGE_PATH)
            print("Raw reference:", REFERENCE_PATH)
            """
        ),
        markdown(
            """
            ## Live CLI inference

            This is the command you can show Louis. It validates the case role,
            fold membership, target version, and SHA-256 of the source CT before
            opening the model. It then runs **only fold 2**, because this scan
            was unseen by fold 2 training.
            """
        ),
        code(
            """
            import os

            RUN_DIR = WORK_ROOT / TARGET_CHOICE / CASE_ID
            if RUN_DIR.exists():
                raise RuntimeError(f"Delete or rename the previous run directory before rerunning: {RUN_DIR}")
            RUN_DIR.mkdir(parents=True)
            output_mask = RUN_DIR / "prediction.nii.gz"
            overlay_dir = RUN_DIR / "views"
            command = [
                "pansegai", "infer",
                "--backend", "nnunetv2", "--device", "cuda",
                "--model-bundle", str(MODEL_BUNDLE),
                "--protocol-manifest", str(PROTOCOL_MANIFEST),
                "--demo-case-id", CASE_ID,
                "--input", str(IMAGE_PATH),
                "--reference", str(REFERENCE_PATH),
                "--output", str(output_mask),
                "--overlay-dir", str(overlay_dir),
            ]
            print("$", " ".join(command))
            environment = dict(os.environ, MPLCONFIGDIR="/kaggle/working/matplotlib")
            subprocess.run(command, check=True, env=environment)
            """
        ),
        code(
            """
            # Show the result in the notebook and print the exact, single-case metric context.
            import json
            from IPython.display import Image, IFrame, display

            metrics_path = overlay_dir / "metrics.json"
            if metrics_path.is_file():
                print(json.dumps(json.loads(metrics_path.read_text()), indent=2))
            else:
                print("No reference metric requested; segmentation overlays are still available.")
            display(Image(filename=str(overlay_dir / "overlay_axial.png")))
            display(Image(filename=str(overlay_dir / "overlay_coronal.png")))
            display(Image(filename=str(overlay_dir / "overlay_sagittal.png")))
            display(IFrame(src=str(overlay_dir / "index.html"), width="100%", height=950))
            print("Mask:", output_mask)
            print("Run provenance:", output_mask.with_name("prediction.json"))
            print("Static viewer:", overlay_dir / "index.html")
            """
        ),
        markdown(
            """
            ## What to say during the demo

            > “This is a live inference on `pancreas_004`. It was held out from
            > fold 2 training, and the command checks that membership and the
            > scan fingerprint before inference. This single result is
            > development fold-2 evidence only. The five axial, coronal and
            > sagittal views let us inspect the full organ extent rather than
            > relying on one visually favourable slice.”

            For the unmerged option, say that the cyan pancreas and pink tumour
            contours are separate classes. For the merged option, say that the
            one foreground is pancreas plus tumour union. Do not compare their
            single-case or single-fold Dice figures as final model rankings.
            """
        ),
    ]
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {NOTEBOOK}")


if __name__ == "__main__":
    build()
