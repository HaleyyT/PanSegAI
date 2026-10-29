"""Native-grid evaluation and fresh matched-pair reporting; no auto-adoption."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
try:
    from pansegai_generalisation_frozen import hd95_mm
except ModuleNotFoundError as error:
    if error.name != "pansegai_generalisation_frozen":
        raise
    # Local repository use only; standalone notebooks bundle the exact module.
    from pansegai.evaluation.generalisation import hd95_mm


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError("Missing case rows")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(validation, reference_root, cases, output):
    """Check all masks/probabilities and recompute Dice, FP/FN, agreed HD95.

    HD95 uses the exact repository hd95_mm, 6-connected surfaces and pooled
    bidirectional voxel-centre distances. Orthogonal affines are required for
    its spacing-only distance convention; reject shear instead of approximating.
    Empty predictions retain infinite HD95 and an explicit failure count.
    """
    ending = ".nii.gz"
    if {p.name[:-7] for p in validation.glob("*.nii.gz")} != set(cases):
        raise ValueError("Missing/extra native masks")
    if {p.stem for p in validation.glob("*.npz")} != set(cases):
        raise ValueError("Missing/extra native probability maps")
    summary = json.loads((validation / "summary.json").read_text())
    records = summary["metric_per_case"]
    saved = {Path(r["prediction_file"]).name[:-7]: r["metrics"]["1"] for r in records}
    if len(saved) != len(records) or set(saved) != set(cases):
        raise ValueError("Saved evaluator scope mismatch")
    rows, reader = [], SimpleITKIO()
    for case in sorted(cases):
        predpath = validation / (case + ending)
        refs = list(reference_root.glob(case + ".nii*"))
        if len(refs) != 1:
            raise ValueError("Ambiguous reference: " + case)
        pred, ref = nib.load(predpath), nib.load(refs[0])
        if pred.shape != ref.shape or not np.allclose(pred.affine, ref.affine, atol=1e-4, rtol=0):
            raise ValueError("Native geometry mismatch: " + case)
        p, r = np.asanyarray(pred.dataobj), np.asanyarray(ref.dataobj)
        if any(not np.isfinite(v).all() or not set(np.unique(v)).issubset({0, 1}) for v in (p, r)):
            raise ValueError("Nonbinary or nonfinite native labels")
        p, r = p.astype(bool), r.astype(bool)
        if not r.any():
            raise ValueError("Unexpected empty pancreas reference")
        spacing = np.linalg.norm(ref.affine[:3, :3], axis=0)
        axes = ref.affine[:3, :3] / spacing
        if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5):
            raise ValueError("Shear requires a separately agreed affine-aware evaluator")
        tp, fp, fn = int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum())
        dice = 2 * tp / (2 * tp + fp + fn)
        if any(saved[case][key] != value for key, value in {"TP": tp, "FP": fp, "FN": fn}.items()) or not np.isclose(dice, saved[case]["Dice"], atol=1e-8, rtol=0):
            raise ValueError("Independent confusion counts disagree with nnU-Net")
        # nnU-Net NPZ array order is SimpleITK ZYX, not nibabel XYZ.
        mask, _ = reader.read_seg(str(predpath))
        with np.load(validation / f"{case}.npz", allow_pickle=False) as archive:
            prob = archive["probabilities"]
        if (prob.shape != (2, *mask.shape[1:]) or not np.isfinite(prob).all()
                or prob.min() < -1e-5 or prob.max() > 1 + 1e-5
                or not np.allclose(prob.sum(0), 1, atol=2e-4)
                or not np.array_equal(prob.argmax(0), mask[0])):
            raise ValueError("Native probability semantics failed: " + case)
        ml = abs(float(np.linalg.det(ref.affine[:3, :3]))) / 1000
        rows.append(dict(case_id=case, TP=tp, FP=fp, FN=fn, dice=dice,
                         precision=tp / int(p.sum()) if p.any() else 0., recall=tp / int(r.sum()),
                         fp_ml=fp * ml, fn_ml=fn * ml,
                         hd95_mm=hd95_mm(p, r, tuple(spacing)), empty_prediction=int(not p.any()),
                         prediction_sha256=sha(predpath), probabilities_sha256=sha(validation / f"{case}.npz"),
                         reference_sha256=sha(refs[0])))
    write_csv(output / "case_metrics.csv", rows)
    return rows


def paired_report(control_root, candidate_root, output):
    """Require fresh FULL arms with identical bindings and initial weights.

    Outputs descriptive paired evidence; manual centre/tail/overlay review and
    scientific acceptance remain separate. Never relabel historical controls.
    """
    control_root, candidate_root, output = map(Path, (control_root, candidate_root, output))
    a, b = [json.loads((p / "experiment_contract.json").read_text()) for p in (control_root, candidate_root)]
    for obj, arm in ((a, "CONTROL"), (b, "APPEARANCE")):
        if (obj.get("status") != "APPEARANCE_FULL_EXECUTION_PASS" or obj.get("mode") != "FULL"
                or obj.get("arm") != arm or obj.get("epochs") != 100
                or obj.get("version") != "ct_mri_bounded_appearance_v1" or obj.get("fold") != 2
                or obj.get("seed") != 20261008):
            raise ValueError("Require both fresh, completed 100-epoch FULL arms")
        expected = {"CT": (149, 74), "MRI": (200, 100)}.get(obj.get("modality"))
        split = obj.get("split", {})
        if (expected is None or (len(split.get("train", [])), len(split.get("val", []))) != expected
                or len(set(split["train"])) != expected[0] or len(set(split["val"])) != expected[1]
                or set(split["train"]) & set(split["val"])):
            raise ValueError("Incomplete frozen FULL cohort")
    for key in ("binding", "split", "seed", "modality", "initial_state_sha256", "case_metadata"):
        if a[key] != b[key]:
            raise ValueError("Unmatched comparison: " + key)
    tables = []
    for root, contract in ((control_root, a), (candidate_root, b)):
        if sha(root / "case_metrics.csv") != contract["case_metrics_sha256"]:
            raise ValueError("Metrics changed since accepted execution")
        with (root / "case_metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        table = {r["case_id"]: r for r in rows}
        if len(table) != len(rows) or set(table) != set(contract["split"]["val"]):
            raise ValueError("Incomplete matched case table")
        tables.append(table)
    rows = []
    for case in sorted(tables[0]):
        old, new = tables[0][case], tables[1][case]
        if old["reference_sha256"] != new["reference_sha256"]:
            raise ValueError("Reference changed between arms")
        row = dict(case_id=case, **a["case_metadata"][case])
        for metric in ("dice", "hd95_mm", "fp_ml", "fn_ml", "precision", "recall"):
            x, y = float(old[metric]), float(new[metric])
            row.update({f"control_{metric}": x, f"candidate_{metric}": y,
                        f"delta_{metric}": y - x if np.isfinite(x) and np.isfinite(y) else "undefined_infinite_distance"})
        rows.append(row)
    if output.exists():
        raise ValueError("Preserve previous reviews: choose a fresh output directory")
    output.mkdir(parents=True)
    write_csv(output / "paired_case_changes.csv", rows)
    delta = np.array([r["delta_dice"] for r in rows])
    rng = np.random.default_rng(20261008)
    means = np.mean(rng.choice(delta, size=(10000, len(delta)), replace=True), axis=1)
    summary = dict(status="DESCRIPTIVE_MATCHED_REVIEW_NOT_ADOPTION", cases=len(rows),
                   mean_dice_change=float(delta.mean()), improved=int((delta > 1e-8).sum()), harmed=int((delta < -1e-8).sum()),
                   conditional_case_bootstrap_95_ci=np.quantile(means, [.025, .975]).tolist(),
                   new_dice_below_050=sum(r["control_dice"] >= .5 and r["candidate_dice"] < .5 for r in rows),
                   control_empty_predictions=a["empty_predictions"], candidate_empty_predictions=b["empty_predictions"],
                   centre_summaries={}, improvement_accepted=False,
                   limitations=["Single fold and seed; asynchronous/CUDA variability remains.",
                                "Case bootstrap is conditional on these known centres, not unseen-centre inference.",
                                "No causal/clinical/generalisation claim or automatic adoption."])
    for group in sorted({r["source"] for r in rows}):
        subset = [r for r in rows if r["source"] == group]
        group_record = dict(n=len(subset), mean_dice_change=float(np.mean([r["delta_dice"] for r in subset])))
        for metric in ("fp_ml", "fn_ml", "hd95_mm"):
            values = [r[f"delta_{metric}"] for r in subset if isinstance(r[f"delta_{metric}"], float)]
            group_record[f"mean_finite_delta_{metric}"] = float(np.mean(values)) if values else None
            group_record[f"undefined_delta_{metric}_cases"] = len(subset) - len(values)
        summary["centre_summaries"][group] = group_record
    summary["source_macro_mean_dice_change"] = float(np.mean([v["mean_dice_change"] for v in summary["centre_summaries"].values()]))
    tail = sorted(rows, key=lambda r: (r["control_dice"], r["case_id"]))[:max(1, int(np.ceil(.1 * len(rows))))]
    summary["fixed_control_bottom_decile"] = dict(case_ids=[r["case_id"] for r in tail],
                     mean_dice_change=float(np.mean([r["delta_dice"] for r in tail])))
    summary["marginal_dice_p10"] = {arm: float(np.quantile([r[f"{arm}_dice"] for r in rows], .1)) for arm in ("control", "candidate")}
    for metric in ("fp_ml", "fn_ml", "hd95_mm"):
        finite = [r[f"delta_{metric}"] for r in rows if isinstance(r[f"delta_{metric}"], float)]
        summary[f"mean_finite_delta_{metric}"] = float(np.mean(finite)) if finite else None
        summary[f"undefined_delta_{metric}_cases"] = len(rows) - len(finite)
    (output / "paired_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(paired_report(args.control, args.candidate, args.output), indent=2))
