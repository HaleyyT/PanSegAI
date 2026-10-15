#!/usr/bin/env python3
"""Generate a self-contained Kaggle notebook from reviewed, testable source files."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    files = ["scripts/run_mri_totalseg_kaggle.py", "scripts/run_mri_approved_kaggle.py",
             "src/pansegai/data/mri_governed_workflow.py", "src/pansegai/data/mri_nnunet_preprocessing.py",
             "src/pansegai/data/mri_audit.py", "src/pansegai/evaluation/mri_totalseg_metrics.py"]
    payload = {name: (ROOT / name).read_text() for name in files}
    for name in ["src/pansegai/__init__.py", "src/pansegai/data/__init__.py", "src/pansegai/evaluation/__init__.py"]:
        payload[name] = ""
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in payload.items()}
    cells = []
    def cell(kind, text):
        item = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code": item.update(execution_count=None, outputs=[])
        cells.append(item)
    cell("markdown", """# PanSegAI — frozen-protocol TotalSegmentator MRI inference v1

Pretrained **`total_mr`**, full-scan inference with pancreas-only evaluation; no training
and no 100/1000-epoch launcher. No coarse pancreas ROI crop: the first Kaggle smoke
showed that shortcut can miss the pancreas entirely on these MRI scans.
Attach exactly these three private datasets:
1. `haleyyt/pansegai-mri-t2-frozen-protocol-v1`
2. `haleyyt/pansegai-mri-t2-source-fingerprints-v1`
3. `haleyyt/pansegai-mri-t2-development-source-v1`

Do not attach CT protocols, nnU-Net preprocessing outputs, or locked MRI cases.
Use Kaggle GPU T4 (one GPU is used) and Internet on for package/weight downloads.
All 300 development pairs are verified even in smoke mode. The frozen source target
is binary pancreas **0→0, 1→1**, not CT's tumour-union mapping. Raw data remain unchanged.
The approved geometry policy is enforced, including documented small exceptions.
This notebook embeds its workflow code; no fourth code dataset is necessary.

First Save & Run All with SMOKE. Inspect the mask and logs; then change only
RUN_SCOPE to FROZEN_DEVELOPMENT and save a new version for the full baseline.
Runtime has not yet been benchmarked on these MRI scans; a smoke test cannot guarantee
that 300 cases fit one session. A nine-hour worker budget stops incomplete runs honestly.
Do not change fast mode halfway through a baseline to meet the limit.
""")
    cell("code", '''# User settings: full inference has no epochs and does not train three models.
RUN_SCOPE = "SMOKE"  # Change to "FROZEN_DEVELOPMENT" after successful smoke review.
SMOKE_CASE_COUNT = 1
TOTAL_BUDGET_SECONDS = 9 * 60 * 60
PER_CASE_TIMEOUT_SECONDS = 30 * 60
''')
    cell("code", '''import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                "TotalSegmentator==2.18.0", "nnunetv2==2.8.1", "nibabel>=5.2,<6",
                "scipy>=1.11,<2", "matplotlib>=3.8,<4"], check=True, timeout=1200)
''')
    cell("code", 'import hashlib, json\nfrom pathlib import Path\nfrom datetime import datetime, timezone\n' +
         'PAYLOAD = ' + repr(payload) + '\nEXPECTED_HASHES = ' + repr(hashes) + '\n' + '''
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
runtime = Path("/kaggle/working") / ("mri_totalseg_runtime_" + stamp)
for relative, source in PAYLOAD.items():
    assert hashlib.sha256(source.encode()).hexdigest() == EXPECTED_HASHES[relative]
    destination = runtime / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source)
output = Path("/kaggle/working/pansegai_totalseg_mri") / stamp
config = dict(input_root="/kaggle/input", output_root=str(output), run_scope=RUN_SCOPE,
              smoke_case_count=SMOKE_CASE_COUNT, total_budget_seconds=TOTAL_BUDGET_SECONDS,
              per_case_timeout_seconds=PER_CASE_TIMEOUT_SECONDS)
config_path = runtime / "config.json"
config_path.write_text(json.dumps(config, indent=2))
(runtime / "embedded_code_hashes.json").write_text(json.dumps(EXPECTED_HASHES, indent=2))
print("Live output:", output)
''')
    cell("code", '''# The worker streams real subprocess logs, validates every prediction grid,
# and refuses to claim completion if any technical error or deadline occurs.
subprocess.run([sys.executable, "-u", str(runtime / "scripts/run_mri_totalseg_kaggle.py"),
                "--config", str(config_path)], check=True)
import shutil
shutil.copy2(runtime / "embedded_code_hashes.json", output / "embedded_code_hashes.json")
shutil.copy2(config_path, output / "run_settings.json")
status = json.loads((output / "status.json").read_text())
print(json.dumps(status, indent=2))
assert status["status"] == ("SMOKE_COMPLETE" if RUN_SCOPE == "SMOKE" else "DEVELOPMENT_COMPLETE")
from IPython.display import display, HTML
display(HTML((output / "index.html").read_text().replace('src="cases/', f'src="/files/{output.relative_to(Path("/kaggle/working"))}/cases/')))
''')
    cell("markdown", """## Interpretation and outputs

- `cases/*/pancreas.nii.gz`: real pretrained-model masks, original image grid.
- `cases/*/overlay.png` and `index.html`: three slices spanning foreground; purple
  prediction, teal reference. Native voxel axes, not a diagnostic oriented viewer.
- `per_case_results.csv`: case/fold/centre, Dice, IoU, precision, recall, HD95 in mm,
  volumes and FP/FN, timings, QC flags and technical failure details.
- `summary.json`, `centre_summary.json`, `cv_fold_summary.json`: case-macro mean/median
  and explicit denominators. These are fixed-model strata, **not trained OOF folds**.
- `verified_source_inventory.csv`, `input_contract.json`, asset/code hashes and logs:
  reproducibility evidence. No locked internal or external evaluation occurs here.

HD95 uses pooled bidirectional 6-connected surface voxel-centre distances in physical
world coordinates, including each volume's affine. Empty predictions remain Dice=0;
HD95 is undefined and its missing denominator is reported, not silently treated as zero.
No NSD is reported because a tolerance has not been prespecified in this MRI protocol.
Approved source-target ambiguity and geometry flags remain visible; they are not repaired.
Pretrained-model training overlap with your dataset is not established: do not claim that
these scans are verified unseen by TotalSegmentator's original training.

Official implementation reference: https://github.com/wasserth/TotalSegmentator/tree/v2.18.0
Research use only. Smoke success is not the full MRI baseline or proof of clinical validity.
""")
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for index, item in enumerate(cells): item["id"] = f"mri-totalseg-{index}"
    path = ROOT / "notebooks/04-07_mri_totalsegmentator_protocol_inference_v1.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=1) + "\n")
    print(path)


if __name__ == "__main__": build()
