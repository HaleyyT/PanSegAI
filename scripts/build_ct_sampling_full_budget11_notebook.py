"""Stage the human-approved 11-hour FULL job without modifying pilot evidence.

This does not submit to Kaggle. Recheck account quota and duplicate versions
immediately before submission. Original scientific modules/notebooks stay intact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import build_ct_sampling_timing_notebook as original
import ct_sampling_budget_amendment as budget

NAME = "05-03_ct_foreground_sampling_fold2_full_budget11_v1.ipynb"


def build(approval_path, amendment_path):
    # This is hash-bound evidence: text-mode newline conversion changes bytes.
    approval_text = Path(approval_path).read_bytes().decode('utf-8')
    evidence = json.loads(approval_text)
    amendment = json.loads(Path(amendment_path).read_text())
    budget.check_amendment(amendment, approval_path)
    admission = budget.validate_amended_approval(evidence, evidence["binding"], evidence["split"],
                    evidence["validated_cases"], evidence["workloads"], 20261008, amendment=amendment)
    notebook = original.build("TIMING")
    settings = notebook["cells"][1]
    text = "".join(settings["source"])
    text = text.replace("RUN_MODE = 'TIMING'", "RUN_MODE = 'FULL'")
    text = text.replace("TIMING_APPROVAL_JSON = ''", "TIMING_APPROVAL_JSON = " + repr(approval_text))
    settings["source"] = text.splitlines(True)
    launcher = Path(budget.__file__).read_text()
    embedding = ("# Reviewed budget-only launcher; original scientific sources above are unchanged.\n"
                 f"budget_source = {launcher!r}\n"
                 f"budget_amendment = {amendment!r}\n"
                 "assert hashlib.sha256(budget_source.encode()).hexdigest() == budget_amendment['budget_launcher_sha256']\n"
                 "(work / 'ct_sampling_budget_amendment.py').write_text(budget_source)\n"
                 "(work / 'budget_amendment.json').write_text(json.dumps(budget_amendment))\n")
    notebook["cells"].insert(5, dict(cell_type="code", metadata={}, source=embedding.splitlines(True),
                                   execution_count=None, outputs=[]))
    execute = next(c for c in notebook["cells"] if c["cell_type"] == "code"
                   and "command = [sys.executable" in "".join(c["source"]))
    text = "".join(execute["source"])
    text = text.replace('ct_sampling_e2_capacity_fold2_{RUN_MODE.lower()}', 'ct_sampling_e2_capacity_fold2_full_budget11')
    text = text.replace('str(work / "ct_sampling_timing_runtime.py")', 'str(work / "ct_sampling_budget_amendment.py")')
    # Preserve EXACT pilot JSON bytes so its original checksum remains valid.
    text = text.replace('approval_path.write_text(json.dumps(json.loads(TIMING_APPROVAL_JSON)))',
                        'approval_path.write_text(TIMING_APPROVAL_JSON, encoding="utf-8", newline="")')
    text = text.replace('command += ["--approval", str(approval_path)]',
                        'command += ["--approval", str(approval_path), "--budget-amendment", str(work / "budget_amendment.json")]')
    execute["source"] = text.splitlines(True)
    notebook["cells"][0]["source"] = """# CT E2: fresh full development run, approved 11-hour compute budget

## Summary and explicit decision

The human accepted Version 3's conservative 10.506-hour total projection and
requested full execution on 13 October 2026. This separate notebook uses an
11-hour total execution budget, leaving one hour below the stated 12-hour
platform maximum. This is not a faster experiment and not a guarantee of duration.

Version 3 still fails its original 10-hour gate. Its exact JSON is preserved,
not relabelled. A separately hashed budget amendment changes only admission and
parent-process deadlines; the three scientific modules are byte-for-byte unchanged.

Fresh 100-epoch SAMPLING training: all 149 frozen training cases; evaluation of
all 74 held-out fold-2 cases. Seed 20261008, crop probability 0.67, merged labels
0->0 / 1->1 / 2->1, plans, loss, augmentation, TTA and native probability exports
are unchanged. No locked/external data, skipped cases or smoke-checkpoint resume.

## Required private inputs and saved-run settings

- `haleyyt/nnu-net-msd-task07-merged-preprocessing-output`
- `haleyyt/haleyyt` (verified frozen protocol)
- `haleyyt/pansegai-nnu-net-ct-merge-fold-2-train` notebook output

Enable Internet and T4 GPU. The trainer uses GPU 0 only on T4 x2. Save & Run All
must use a 39600-second limit, with persistent `/kaggle/working` outputs.
Fresh quota/remaining-job reservations and absence of an equivalent full version
must be checked before submission. This staged file is not a running Kaggle job.
""".splitlines(True)
    notebook["cells"][-1]["source"] = """## Interpretation and acceptance

The original five-epoch pilot is technical evidence, not trained-model performance.
The original capacity estimator/margins remain unchanged: measured setup, 25%
training margin, 50% evaluation margin and 30-minute reporting reserve.
Only the human-approved total budget is now 11 hours rather than 10.

Retain `budget_amendment.json`, the exact reviewed pilot JSON, final checkpoint,
full-run contract, all 74 native masks/probabilities, paired case analyses,
failure plots and audits. Verify all epochs, cases, geometry, finite outputs and
actual duration before accepting execution. A historical/single-fold comparison
does not establish causal improvement or unseen-centre generalisation.
""".splitlines(True)
    for index, cell in enumerate(notebook["cells"]):
        cell["id"] = f"ct-e2-full-budget11-{index:02d}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "ct-e2-full-budget11", "exec")
    return notebook, admission


def stage(approval_path, amendment_path):
    notebook, admission = build(approval_path, amendment_path)
    target = original.ROOT / "data/kaggle_uploads/ct_sampling_e2/fold2/capacity_v2/full_budget11"
    target.mkdir(parents=True, exist_ok=True)
    source = json.dumps(notebook, indent=1) + "\n"
    (target / NAME).write_text(source)
    metadata = json.loads((target.parent / "timing/kernel-metadata.json").read_text())
    metadata["code_file"] = NAME
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (original.ROOT / "notebooks" / NAME).write_text(source)
    return dict(staged_directory=str(target), notebook_sha256=hashlib.sha256(source.encode()).hexdigest(),
                admission=admission, submitted=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--budget-amendment", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.approval, args.budget_amendment), indent=2))
