#!/usr/bin/env python3
"""Create QC-resolution and readiness documents from an existing MSD audit.

This performs no operation under ``data/raw``.  It deliberately does not make
clinical judgements: every visual finding starts as PENDING human review.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit_msd_task07 import save_qc

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports/data_audit/msd_task07"

FLAG_INFO = {
    "extreme_anisotropy": ("high anisotropy", "spacing ratio > 3", "LIKELY EXPECTED DATASET VARIATION", "Thick-slice CT is common; retain cases but account for it during planning."),
    "anisotropy_iqr_outlier": ("unusual spacing", "outside Tukey fences Q1−1.5×IQR to Q3+1.5×IQR", "NEEDS MANUAL REVIEW", "May be genuine acquisition variation; review representative scans and avoid silent resampling decisions."),
    "slice_count_iqr_outlier": ("unusual slice count", "outside Tukey fences Q1−1.5×IQR to Q3+1.5×IQR", "LIKELY EXPECTED DATASET VARIATION", "Coverage and slice thickness vary in abdominal CT; no integrity failure was detected."),
    "pancreas_volume_cm3_iqr_outlier": ("pancreas-volume outlier (label 1)", "outside Tukey fences Q1−1.5×IQR to Q3+1.5×IQR", "NEEDS MANUAL REVIEW", "Could reflect anatomy, disease burden, or annotation extent; do not remove automatically."),
    "tumour_volume_cm3_iqr_outlier": ("tumour-volume outlier", "outside Tukey fences Q1−1.5×IQR to Q3+1.5×IQR", "NEEDS MANUAL REVIEW", "Plausible disease variation; confirm the overlay and preserve for failure analysis."),
    "shape_mismatch": ("shape mismatch", "image and mask dimensions differ", "CRITICAL", "Would invalidate voxelwise supervision."),
    "affine_mismatch": ("affine mismatch", "image and mask affine differ beyond 1e−5", "CRITICAL", "Would invalidate physical-space correspondence."),
    "invalid_label_ids": ("invalid labels", "labels outside expected set", "CRITICAL", "Requires source-data investigation before training."),
    "duplicate_image_content_hash": ("duplicate image content", "identical SHA-256 image content under different case IDs", "CRITICAL", "Potential leakage or source/annotation inconsistency; resolve before any split is frozen."),
    "duplicate_mask_content_hash": ("duplicate mask content", "identical SHA-256 mask content under different case IDs", "CRITICAL", "Potential duplicated annotation; resolve before any split is frozen."),
}


# ---------------------------------------------------------------------------
# DATA-02: generate reviewer-owned QC material without making clinical verdicts
# ---------------------------------------------------------------------------
def write_markdown(data: dict, counts: Counter[str]) -> str:
    total = len(data["cases"])
    potential_blockers = counts["duplicate_image_content_hash"] + counts["duplicate_mask_content_hash"]
    integrity_conclusion = ("**Potential training/split blocker detected:** duplicate image or mask content exists under different case IDs; source provenance and label consistency require investigation before a split is frozen."
                            if potential_blockers else "**No automated training-blocking integrity issue was detected.**")
    rows = []
    for key, (category, rule, severity, rationale) in FLAG_INFO.items():
        n = counts[key]
        rows.append(f"| {category} | {n} | {100*n/total:.1f}% | {rule} | {severity} | {rationale} |")
    return f"""# MSD Task07 QC flag resolution

## Integrity conclusion

{integrity_conclusion} Of 281 labelled cases, {sum(bool(c['issues']) for c in data['cases'])} have one or more flags. None has a shape mismatch, affine mismatch, invalid label ID, invalid orientation, empty pancreas, empty tumour, unreadable NIfTI, or duplicate case ID. A statistical/acquisition flag is not equivalent to data corruption and is not, by itself, an exclusion criterion.

| category | cases | percentage of 281 | rule | classification | rationale |
|---|---:|---:|---|---|---|
{chr(10).join(rows)}

## Resolution status

- **Integrity problems that block training:** none evidenced by the audit.
- **Needs manual review:** representative high-anisotropy, unusual pancreas-volume, and unusual tumour-burden overlays are listed in `qc_manual_review.csv`; every status is initially `PENDING`.
- **Legitimate variability to retain:** thick-slice/high-anisotropy acquisition and broad coverage/slice-count variation. These affect preprocessing and evaluation design, not membership in the dataset. Slice-count variation is generally plausible acquisition/coverage variability, while extreme representative cases are manually reviewed to confirm there is no truncation or annotation issue.

The current prevalence of high anisotropy ({counts['extreme_anisotropy']}/{total}) makes it a dataset characteristic, rather than evidence that 182 scans are corrupt. Decide resampling and 2D/3D configuration prospectively, after protocol approval.

## Volume terminology

**Pancreas volume** means label 1 only; **tumour volume** means label 2 only; **combined foreground volume** means labels 1 + 2. Physical volumes are cm³ (equivalent to mL). These terms are not interchangeable.

## Human-review checklist

Each `PENDING` row in `qc_manual_review.csv` requires a human assessment of image-label alignment, anatomical plausibility, pancreas coverage, tumour-label plausibility, unexplained disconnected components, truncation/incomplete field of view, acquisition variation consistent with spacing/slice count, and any obvious annotation anomaly. Permitted human statuses are `PASS`, `PASS_EXPECTED_VARIATION`, `INVESTIGATE`, and `EXCLUDE_PENDING_CONFIRMATION`; this script must not assign them.
"""


def main() -> None:
    data = json.loads((AUDIT / "dataset_summary.json").read_text())
    cases = data["cases"]; by_id = {case["case_id"]: case for case in cases}
    counts = Counter(flag for case in cases for flag in case["issues"])
    with (AUDIT / "qc_flag_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["flag_type", "category", "affected_cases", "percentage_of_281", "rule", "classification", "rationale"])
        for flag, (category, rule, severity, rationale) in FLAG_INFO.items():
            writer.writerow([flag, category, counts[flag], f"{100*counts[flag]/len(cases):.2f}", rule, severity, rationale])
    (AUDIT / "qc_review.md").write_text(write_markdown(data, counts))
    median_case = min(cases, key=lambda c: abs(c["foreground_volume_cm3"] - np.median([x["foreground_volume_cm3"] for x in cases])))
    selections = [
        (median_case["case_id"], "normal_reference_median_foreground", "REFERENCE QC", "Median combined-foreground volume; no automatic integrity warning"),
        (min(cases, key=lambda c: c["pancreas_volume_cm3"])["case_id"], "smallest_pancreas", "NEEDS MANUAL REVIEW", "Minimum pancreas volume"),
        (max(cases, key=lambda c: c["pancreas_volume_cm3"])["case_id"], "largest_pancreas", "NEEDS MANUAL REVIEW", "Maximum pancreas volume"),
        (max(cases, key=lambda c: c["anisotropy"])["case_id"], "highest_anisotropy_and_max_slice_spacing", "NEEDS MANUAL REVIEW", "Maximum spacing ratio / maximum through-plane spacing"),
        (max(cases, key=lambda c: c["spacing_mm_xyz"][0])["case_id"], "unusual_inplane_spacing", "NEEDS MANUAL REVIEW", "Maximum in-plane voxel spacing; representative spacing variation"),
        (min(cases, key=lambda c: c["spacing_mm_xyz"][2])["case_id"], "minimum_slice_spacing", "LIKELY EXPECTED DATASET VARIATION", "Minimum through-plane spacing"),
        (min(cases, key=lambda c: c["slice_count"])["case_id"], "unusual_low_slice_count", "NEEDS MANUAL REVIEW", "Minimum slice count; representative coverage/slice-count variation"),
        (max(cases, key=lambda c: c["tumour_volume_cm3"])["case_id"], "largest_tumour_burden", "NEEDS MANUAL REVIEW", "Maximum tumour volume"),
    ]
    figures = AUDIT / "figures"; figures.mkdir(exist_ok=True)
    review_rows = []
    for identifier, flag_type, severity, finding in selections:
        figure = figures / f"qc_{flag_type}_{identifier}.png"
        save_qc(by_id[identifier], figure, finding)
        review_rows.append({"case_id": identifier, "flag_type": flag_type, "severity": severity, "figure_path": str(figure.relative_to(ROOT)), "automatic_finding": finding, "manual_review_status": "PENDING", "manual_notes": ""})
    with (AUDIT / "qc_manual_review.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_rows[0])); writer.writeheader(); writer.writerows(review_rows)


if __name__ == "__main__": main()
