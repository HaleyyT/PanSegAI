"""MRI acquisition QC and honest case/centre-level evaluation.

Distances use 6-connected boundary voxel centres in physical millimetres, with
pooled bidirectional HD95, matching the project's MRI analysis convention.
Undefined empty-mask distances stay None; failed cases are explicitly counted.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle

import blosc2
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure, label, gaussian_filter
from scipy.spatial import cKDTree
import mri_z_acquisition as acquisition


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot hide missing cases in an empty metrics table")
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def binary_metrics(prediction, reference, affine):
    p, r = np.asarray(prediction), np.asarray(reference)
    if p.shape != r.shape or p.ndim != 3 or any(not np.isfinite(v).all() or not set(np.unique(v)).issubset({0, 1}) for v in (p, r)):
        raise ValueError("Expected finite paired binary MRI masks")
    affine = np.asarray(affine)
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        raise ValueError("Invalid MRI physical affine")
    p, r = p.astype(bool), r.astype(bool)
    nr, npred = int(r.sum()), int(p.sum())
    if nr == 0:
        raise ValueError("Frozen pancreas references must contain foreground")
    tp, fp, fn = int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum())
    ml = abs(float(np.linalg.det(affine[:3, :3]))) / 1000
    distances, hd95, assd, remote_cases, remote_ml = None, None, None, 0, 0.
    boundary = r ^ binary_erosion(r, generate_binary_structure(3, 1), border_value=0)
    rpoints = np.argwhere(boundary) @ affine[:3, :3].T + affine[:3, 3]
    rtree = cKDTree(rpoints)
    if npred:
        pb = p ^ binary_erosion(p, generate_binary_structure(3, 1), border_value=0)
        ppoints = np.argwhere(pb) @ affine[:3, :3].T + affine[:3, 3]
        distances = np.concatenate([rtree.query(ppoints)[0], cKDTree(ppoints).query(rpoints)[0]])
        hd95, assd = float(np.percentile(distances, 95)), float(np.mean(distances))
        components, ncomponents = label(p, np.ones((3, 3, 3), dtype=bool))
        sizes = np.bincount(components.ravel())
        for component in range(1, ncomponents + 1):
            if sizes[component] * ml < 10:
                continue
            mask = components == component
            if (mask & r).any():
                continue
            cb = mask ^ binary_erosion(mask, generate_binary_structure(3, 1), border_value=0)
            points = np.argwhere(cb) @ affine[:3, :3].T + affine[:3, 3]
            if float(rtree.query(points)[0].min()) > 100:
                remote_cases += 1
                remote_ml += int(sizes[component]) * ml
    return {"TP": tp, "FP": fp, "FN": fn, "dice": 2 * tp / (npred + nr),
            "precision": tp / npred if npred else 0., "recall": tp / nr,
            "fp_ml": fp * ml, "fn_ml": fn * ml, "reference_ml": nr * ml,
            "prediction_ml": npred * ml, "hd95_mm": hd95, "assd_mm": assd,
            "empty_prediction": int(npred == 0), "remote_fp_components": remote_cases,
            "remote_fp_ml": remote_ml}


def evaluate_exports(validation, folder, cases, table):
    observed = {p.name.removesuffix(".nii.gz") for p in validation.glob("*.nii.gz")}
    if observed != set(cases):
        raise ValueError("MRI export membership differs from held-out scope")
    summary = json.loads((validation / "summary.json").read_text())
    saved = {Path(row["prediction_file"]).name.removesuffix(".nii.gz"): row["metrics"]["1"] for row in summary["metric_per_case"]}
    if set(saved) != set(cases):
        raise ValueError("MRI saved evaluator membership differs from exports")
    rows = []
    for case in sorted(cases):
        predpath, refpath = validation / f"{case}.nii.gz", folder / "gt_segmentations" / f"{case}.nii.gz"
        pred, ref = nib.load(predpath), nib.load(refpath)
        if pred.shape != ref.shape or not np.allclose(pred.affine, ref.affine, atol=1e-4, rtol=0):
            raise ValueError("MRI native-grid geometry changed: " + case)
        metrics = binary_metrics(np.asanyarray(pred.dataobj), np.asanyarray(ref.dataobj), ref.affine)
        if any(metrics[k] != int(saved[case][k]) for k in ("TP", "FP", "FN")) or not np.isclose(metrics["dice"], saved[case]["Dice"], atol=1e-8):
            raise ValueError("Independent MRI confusion/Dice disagrees with saved evaluator: " + case)
        rows.append({"case_id": case, **metrics,
                     "prediction_sha256": hashlib.sha256(predpath.read_bytes()).hexdigest(),
                     "reference_sha256": hashlib.sha256(refpath.read_bytes()).hexdigest()})
    write_csv(table, rows)
    return rows


def training_visibility_qc(folder, config, policy, output):
    """Training-only visual examples, never used to select evaluation patients."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    destination = output / "training_acquisition_qc"
    destination.mkdir()
    candidates = policy["training_case_ids"]
    # One example per source prefix plus finest native acquisition. This uses
    # only training membership/acquisition, not model errors or held-out Dice.
    selected = []
    for prefix in sorted({c.split("_")[0] for c in candidates}):
        ids = [c for c in candidates if c.startswith(prefix + "_")]
        selected.append(min(ids, key=lambda c: (policy["native_spacing_by_case"][c][0], c)))
    coarse = max(candidates, key=lambda c: (policy["native_spacing_by_case"][c][0], c))
    if coarse not in selected:
        selected.append(coarse)
    records = []
    for index, case in enumerate(selected):
        arrays = folder / config["data_identifier"]
        data = blosc2.open(str(arrays / f"{case}.b2nd"), mode="r")
        seg = blosc2.open(str(arrays / f"{case}_seg.b2nd"), mode="r")
        with (arrays / f"{case}.pkl").open("rb") as handle:
            props = pickle.load(handle)
        points = np.asarray(props["class_locations"][1])[:, 1:]
        centre = np.median(points, axis=0).astype(int)
        sizes = np.minimum(config["patch_size"], np.asarray(data.shape[1:]))
        lo = np.maximum(0, np.minimum(centre - sizes // 2, np.asarray(data.shape[1:]) - sizes))
        bbox = [[int(a), int(a + b)] for a, b in zip(lo, sizes)]
        original = acquisition.acquire_patch(data, bbox, {"applied": False})
        labels = acquisition.crop_and_pad_nd(seg, bbox, -1).copy()
        parameters = acquisition.parameters(policy, policy["native_spacing_by_case"][case][0], np.random.default_rng(20261008 + index), force=True)
        modified = acquisition.acquire_patch(data, bbox, parameters)
        if not np.array_equal(labels, acquisition.crop_and_pad_nd(seg, bbox, -1)):
            raise ValueError("QC operator modified source segmentation")
        composed = gaussian_filter(modified, sigma=(0, 1, 1, 1))
        z = int(np.clip(centre[0] - lo[0], 0, original.shape[1] - 1))
        y = int(np.clip(centre[1] - lo[1], 0, original.shape[2] - 1))
        fig, axes = plt.subplots(2, 4, figsize=(14, 8))
        images = [original, modified, modified-original, composed]
        vmin, vmax = np.quantile(original, [.01, .99])
        delta_max = max(float(np.max(np.abs(modified-original))), 1e-6)
        for row in range(2):
            for column, (volume, title) in enumerate(zip(images, ["Original", "Bounded Z acquisition", "Signed difference", "Composed stock-blur envelope"])):
                ax = axes[row, column]
                image = volume[0, z] if row == 0 else volume[0, :, y, :]
                mask = labels[0, z] == 1 if row == 0 else labels[0, :, y, :] == 1
                limits = dict(vmin=-delta_max, vmax=delta_max, cmap="coolwarm") if column == 2 else dict(vmin=vmin, vmax=vmax, cmap="gray")
                aspect = 1 if row == 0 else config["spacing"][0] / config["spacing"][2]
                ax.imshow(image, aspect=aspect, **limits)
                if mask.any():
                    ax.contour(mask, levels=[.5], colors="cyan", linewidths=.6)
                ax.set_title(title + (" (Z slice)" if row == 0 else " (Z/X view)"), fontsize=9)
                ax.axis("off")
        detail = (f"native Z={policy['native_spacing_by_case'][case][0]:.2f} mm; target={parameters['target_mm']:.2f} mm; sigma={parameters['sigma_voxels']:.2f} vox"
                  if parameters["applied"] else "SKIPPED: native scale at/above cap; no additional degradation")
        fig.suptitle(f"{case}: TRAINING-only; unchanged cyan reference contour\n{detail}\nOriginal/augmented/composed share display limits; difference uses symmetric limits", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, .92))
        fig.savefig(destination / f"{case}.png", dpi=140)
        plt.close(fig)
        np.savez_compressed(destination / f"{case}.npz", original=original, augmented=modified, labels=labels)
        records.append({"case_id": case, "bbox": bbox, "parameters": parameters,
                        "image_shape_preserved": original.shape == modified.shape, "labels_preserved": True,
                        "warning": "Computational training-only visibility evidence; not qualified clinical adjudication"})
    write_json(destination / "qc_contract.json", records)


def summarise(rows):
    dice = [r["dice"] for r in rows]
    finite_hd = [r["hd95_mm"] for r in rows if r["hd95_mm"] is not None]
    return {"n": len(rows), "mean_dice": float(np.mean(dice)), "p10_dice": float(np.quantile(dice, .1)),
            "mean_recall": float(np.mean([r["recall"] for r in rows])),
            "mean_precision": float(np.mean([r["precision"] for r in rows])),
            "mean_fp_ml": float(np.mean([r["fp_ml"] for r in rows])),
            "mean_fn_ml": float(np.mean([r["fn_ml"] for r in rows])),
            "mean_hd95_mm_finite_only": float(np.mean(finite_hd)) if finite_hd else None,
            "undefined_hd95_cases": len(rows) - len(finite_hd),
            "dice_below_070": sum(r["dice"] < .7 for r in rows),
            "dice_below_050": sum(r["dice"] < .5 for r in rows),
            "recall_below_050": sum(r["recall"] < .5 for r in rows),
            "empty_predictions": sum(r["empty_prediction"] for r in rows),
            "remote_fp_cases": sum(r["remote_fp_components"] > 0 for r in rows),
            "remote_fp_ml": sum(r["remote_fp_ml"] for r in rows)}


def full_report(metrics, metadata, output, arm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [{**r, "centre": metadata[r["case_id"]]["canonical_centre"]} for r in metrics]
    write_csv(output / "case_metrics_with_centres.csv", rows)
    groups = {c: [r for r in rows if r["centre"] == c] for c in sorted({r["centre"] for r in rows})}
    centres = {c: summarise(v) for c, v in groups.items()}
    summary = {"overall": summarise(rows), "centres": centres,
               "centre_macro_dice": float(np.mean([v["mean_dice"] for v in centres.values()])),
               "improvement_proven": False, "reason": "Requires fresh matched-control comparison; historical baseline is not a same-seed control",
               "claim_scope": "Known-centre held-out development cases; not unseen-centre evaluation"}
    write_json(output / "full_metrics_summary.json", summary)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].boxplot([[r["dice"] for r in v] for v in groups.values()], tick_labels=[c.split()[0] for c in groups])
    axes[0].set_title("Held-out Dice by known centre")
    axes[1].scatter([r["fp_ml"] for r in rows], [r["fn_ml"] for r in rows], alpha=.65)
    axes[1].set(xlabel="False-positive mL", ylabel="False-negative mL", title="Two-sided error balance")
    axes[2].plot(np.sort([r["dice"] for r in rows]), np.arange(1, len(rows)+1)/len(rows))
    axes[2].set(xlabel="Dice", ylabel="Case cumulative fraction", title="Lower-tail cases remain visible")
    fig.tight_layout()
    fig.savefig(output / "centre_and_failure_summary.png", dpi=160)
    plt.close(fig)


def compare(control_root, candidate_root, output):
    """Paired, centre-stratified comparison; all harms reported, no case removal."""
    controls = json.loads((control_root / "experiment_contract.json").read_text())
    candidate = json.loads((candidate_root / "experiment_contract.json").read_text())
    if (any(c["status"] != "MRI_Z_FULL_EXECUTION_PASS" for c in (controls, candidate))
            or controls["arm"] != "CONTROL" or candidate["arm"] != "Z_ACQUISITION"
            or any(controls[k] != candidate[k] for k in ("binding", "split", "seed", "fold", "epochs"))):
        raise ValueError("Require complete, scientifically/software-matched fresh control and candidate")
    initial = []
    for root in (control_root, candidate_root):
        paths = list(root.rglob("initialisation.json"))
        if len(paths) != 1:
            raise ValueError("Missing/ambiguous matched initial parameter hash")
        initial.append(json.loads(paths[0].read_text())["initial_state_sha256"])
    if initial[0] != initial[1]:
        raise ValueError("Control/candidate initial parameters were not matched")
    def read(root):
        with (root / "case_metrics_with_centres.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 100 or len({r["case_id"] for r in rows}) != 100:
            raise ValueError("Missing/duplicate paired rows")
        contract = controls if root == control_root else candidate
        if hashlib.sha256((root / "case_metrics_with_centres.csv").read_bytes()).hexdigest() != contract["case_metrics_sha256"]:
            raise ValueError("Paired case table checksum mismatch")
        return {r["case_id"]: r for r in rows}
    base, new = read(control_root), read(candidate_root)
    if set(base) != set(new) or len(base) != 100:
        raise ValueError("Incomplete/mismatched held-out cases")
    output.mkdir(parents=True, exist_ok=False)
    deltas = []
    numeric = ["dice", "recall", "precision", "fp_ml", "fn_ml", "hd95_mm", "assd_mm", "empty_prediction", "remote_fp_components", "remote_fp_ml"]
    for case in sorted(base):
        if base[case]["reference_sha256"] != new[case]["reference_sha256"] or base[case]["centre"] != new[case]["centre"]:
            raise ValueError("Paired reference/centre identity changed")
        row = {"case_id": case, "centre": base[case]["centre"]}
        for key in numeric:
            a, b = base[case][key], new[case][key]
            row[f"control_{key}"] = float(a) if a else None
            row[f"candidate_{key}"] = float(b) if b else None
            row[f"delta_{key}"] = float(b) - float(a) if a and b else None
        deltas.append(row)
    write_csv(output / "paired_case_deltas.csv", deltas)
    centres = sorted({r["centre"] for r in deltas})
    centre_deltas = {c: float(np.mean([r["delta_dice"] for r in deltas if r["centre"] == c])) for c in centres}
    centre_safeguards = {c: {metric: float(np.mean([r[f"delta_{metric}"] for r in deltas if r["centre"] == c]))
                           for metric in ("dice", "recall", "precision")} for c in centres}
    rng = np.random.default_rng(20261008)
    draws = np.zeros(10000)
    for c in centres:
        values = np.array([r["delta_dice"] for r in deltas if r["centre"] == c])
        draws += values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1) / len(centres)
    def restore(mapping):
        return [{**r, **{k: float(r[k]) if r[k] else None for k in numeric}} for r in mapping.values()]
    old_summary, new_summary = summarise(restore(base)), summarise(restore(new))
    macro = float(np.mean(list(centre_deltas.values())))
    benefit = macro >= .02 or (new_summary["p10_dice"] - old_summary["p10_dice"] >= .05 and macro > 0)
    # Stringent engineering target, not a clinical MCID. Small benefits remain
    # measured evidence but do not become the requested meaningful success.
    no_harm = (min(centre_deltas.values()) >= -.01
        and all(v["recall"] >= -.02 and v["precision"] >= -.01 for v in centre_safeguards.values())
        and new_summary["mean_dice"] >= old_summary["mean_dice"]
        and new_summary["p10_dice"] >= old_summary["p10_dice"]
        and all(new_summary[k] <= old_summary[k] for k in ["dice_below_050", "recall_below_050", "empty_predictions", "remote_fp_cases", "remote_fp_ml", "mean_fp_ml", "mean_fn_ml", "undefined_hd95_cases"])
        and new_summary["mean_precision"] >= old_summary["mean_precision"]
        and new_summary["mean_recall"] >= old_summary["mean_recall"]
        and new_summary["mean_hd95_mm_finite_only"] is not None
        and old_summary["mean_hd95_mm_finite_only"] is not None
        and new_summary["mean_hd95_mm_finite_only"] <= old_summary["mean_hd95_mm_finite_only"])
    write_json(output / "paired_decision.json", {"centre_dice_deltas": centre_deltas, "centre_safeguards": centre_safeguards,
        "macro_dice_delta": macro, "conditional_paired_centre_stratified_ci95": np.quantile(draws, [.025, .975]).tolist(),
        "control": old_summary, "candidate": new_summary, "meaningful_benefit_target_pass": benefit,
        "no_tradeoff_harm_gate_pass": no_harm, "pilot_promising_not_adopted": benefit and no_harm,
        "limitations": "One post-hoc-selected fold/seed; asynchronous nondeterminism and retraining uncertainty; not an unseen-centre or clinical claim"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    compare(a.control, a.candidate, a.output)
