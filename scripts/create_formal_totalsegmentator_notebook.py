#!/usr/bin/env python3
"""Create the Week 7 formal TotalSegmentator Kaggle notebook.

The source notebook is the Kaggle-passed four-case runner. This generator does
not change it: it copies the proven environment/bootstrap design and makes a
separate formal artifact that refuses any scope except the frozen 223-case MSD
development cohort. The generated notebook remains repository-independent so
it can run as a Kaggle upload.
"""
from __future__ import annotations

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPOSITORY_ROOT.parent / "code-review" / "haley" / "cp-totalsegmentator-3.ipynb"
TARGET = REPOSITORY_ROOT / "docs" / "private" / "PanSegAI_W7_formal_TotalSegmentator_CT.ipynb"


def replace_once(source: str, old: str, new: str, *, description: str) -> str:
    """Make a guarded source replacement so source-notebook drift fails loudly."""
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one {description} block; found {source.count(old)}.")
    return source.replace(old, new)


def main() -> int:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Kaggle-tested source notebook is missing: {SOURCE}")
    notebook = json.loads(SOURCE.read_text())
    if len(notebook.get("cells", [])) != 5:
        raise RuntimeError("Unexpected source notebook layout; refuse to generate a formal runner blindly.")

    notebook["cells"][0]["source"] = """# PanSegAI Week 7 — formal TotalSegmentator CT comparator

**Purpose.** This is the formal, development-only TotalSegmentator comparator
for the approved MSD Task07 CT protocol. It is derived from the Kaggle-passed
four-case smoke runner, but it is intentionally a separate artifact: it always
requires the frozen split and evaluates exactly its 223 development cases.

**What it does.** It validates the immutable raw source, checks source hashes,
runs standard-resolution pancreas inference, calculates the approved
parenchyma-only Dice/HD95/volume metrics, separates prediction over source
background from prediction over source tumour label 2, and saves complete
provenance plus a compact evidence bundle.

**What it does not do.** It does not train a model, create the nnU-Net derived
dataset, run nnU-Net folds, use the 56 locked internal-test cases, or use AMOS.
AMOS CT is an external-only cohort pending its own audit and semantic approval.

**Kaggle setup.** Attach only (1) the full raw MSD Task07 dataset and (2) the
small private frozen-protocol dataset containing the frozen `manifest.csv` and
the primary eligibility CSV. Enable a GPU and Internet, then use **Save Version
→ Save & Run All**. Do not attach AMOS to this run.
""".splitlines(keepends=True)

    worker = "".join(notebook["cells"][3]["source"])
    worker = replace_once(
        worker,
        'RUN_SCOPE = "SMOKE"  # SMOKE | FULL_ELIGIBLE_EXPLORATORY | FROZEN_DEVELOPMENT',
        'RUN_SCOPE = "FROZEN_DEVELOPMENT"  # Formal W7-05: exactly the approved 223 MSD development cases.',
        description="run-scope configuration",
    )
    worker = replace_once(
        worker,
        'INPUT_ROOT = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path("./kaggle_input")\n'
        'WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./kaggle_working")\n',
        'INPUT_ROOT = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path("./kaggle_input")\n'
        'WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./kaggle_working")\n'
        '# A small frozen-protocol ZIP is allowed as a Kaggle input. Only the\n'
        '# named metadata files are unpacked into working storage; raw CT ZIPs\n'
        '# continue through the separate lazy raw-data reader below.\n'
        'PROTOCOL_EXTRACT_ROOT = WORK_ROOT / "frozen_protocol_input"\n',
        description="Kaggle input roots",
    )
    worker = replace_once(
        worker,
        'def csv_candidates(required_fields: set[str]) -> list[Path]:\n'
        '    """Find an attached CSV by schema rather than fragile Kaggle dataset slugs."""\n'
        '    candidates = []\n'
        '    for path in INPUT_ROOT.rglob("*.csv"):\n'
        '        try:\n'
        '            with path.open(newline="") as handle:\n'
        '                fields = set(next(csv.reader(handle)))\n'
        '            if required_fields <= fields:\n'
        '                candidates.append(path)\n'
        '        except (OSError, StopIteration, UnicodeDecodeError):\n'
        '            continue\n'
        '    return sorted(candidates)\n',
        '''def sha256_text_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def materialise_frozen_protocol_zip() -> None:
    """Unpack one small, checksum-verified protocol ZIP and nothing else."""
    required = {"manifest.csv", "primary_eligibility_manifest.csv"}
    archive_matches = []
    for archive_path in INPUT_ROOT.rglob("*.zip"):
        try:
            with zipfile.ZipFile(archive_path) as archive:
                members = {Path(member).name: member for member in archive.namelist() if not Path(member).name.startswith("._")}
                if required <= set(members):
                    archive_matches.append((archive_path, members))
        except zipfile.BadZipFile:
            continue
    if not archive_matches:
        return
    if len(archive_matches) != 1:
        raise RuntimeError(f"Expected at most one frozen-protocol ZIP, found {[str(item[0]) for item in archive_matches]}. Attach one protocol input only.")
    archive_path, members = archive_matches[0]
    if PROTOCOL_EXTRACT_ROOT.exists():
        shutil.rmtree(PROTOCOL_EXTRACT_ROOT)
    PROTOCOL_EXTRACT_ROOT.mkdir(parents=True)
    allowed = {"manifest.csv", "primary_eligibility_manifest.csv", "provenance.json", "subgroup_support.csv", "README.md", "SHA256SUMS"}
    with zipfile.ZipFile(archive_path) as archive:
        for name in sorted(allowed & set(members)):
            # Write by basename only; no member path is trusted or expanded.
            (PROTOCOL_EXTRACT_ROOT / name).write_bytes(archive.read(members[name]))
    sums_path = PROTOCOL_EXTRACT_ROOT / "SHA256SUMS"
    if sums_path.is_file():
        for line in sums_path.read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            candidate = PROTOCOL_EXTRACT_ROOT / name.strip()
            if not candidate.is_file() or sha256_text_file(candidate) != expected:
                raise RuntimeError(f"Frozen-protocol ZIP checksum mismatch: {name}")
    print(f"Checksum-verified frozen protocol ZIP: {archive_path}")

materialise_frozen_protocol_zip()

def csv_candidates(required_fields: set[str]) -> list[Path]:
    """Find a manifest by schema in an attached folder or verified protocol ZIP."""
    candidates = []
    for search_root in (INPUT_ROOT, PROTOCOL_EXTRACT_ROOT):
        if not search_root.is_dir():
            continue
        for path in search_root.rglob("*.csv"):
            try:
                with path.open(newline="") as handle:
                    fields = set(next(csv.reader(handle)))
                if required_fields <= fields:
                    candidates.append(path)
            except (OSError, StopIteration, UnicodeDecodeError):
                continue
    return sorted(candidates)
''',
        description="manifest discovery",
    )
    worker = replace_once(
        worker,
        '    selected_ids = sorted(row["case_id"] for row in split_rows if row["role"] == "development")\n'
        '    if len(selected_ids) != 223 or not set(selected_ids) <= approved:\n'
        '        raise RuntimeError(f"Formal run blocked: expected 223 eligible development cases, found {len(selected_ids)}")\n'
        '    VERIFY_SOURCE_HASHES = True\n',
        '    selected_ids = sorted(row["case_id"] for row in split_rows if row["role"] == "development")\n'
        '    locked_ids = sorted(row["case_id"] for row in split_rows if row["role"] == "internal_test")\n'
        '    fold_counts = {fold: sum(row["role"] == "development" and row["cv_fold"] == fold for row in split_rows) for fold in ("0", "1", "2")}\n'
        '    if len(selected_ids) != 223 or len(locked_ids) != 56 or not set(selected_ids) <= approved:\n'
        '        raise RuntimeError("Formal run blocked: frozen manifest must contain exactly 223 development and 56 locked internal-test cases.")\n'
        '    if sorted(fold_counts.values()) != [74, 74, 75]:\n'
        '        raise RuntimeError(f"Formal run blocked: expected 75/74/74 development folds, found {fold_counts}")\n'
        '    if set(selected_ids) & set(locked_ids):\n'
        '        raise RuntimeError("Formal run blocked: development and locked-test membership overlaps.")\n'
        '    VERIFY_SOURCE_HASHES = True\n',
        description="frozen-cohort selection",
    )
    worker = replace_once(
        worker,
        '    "split_manifest": str(SPLIT_PATH) if SPLIT_PATH else None, "selected_cases": len(selected_ids),\n'
        '    "scope_interpretation": scope_interpretation, "excluded_primary": ["pancreas_290", "pancreas_291"],\n',
        '    "split_manifest": str(SPLIT_PATH) if SPLIT_PATH else None, "selected_cases": len(selected_ids),\n'
        '    "locked_internal_test_cases": len(locked_ids) if RUN_SCOPE == "FROZEN_DEVELOPMENT" else None,\n'
        '    "development_fold_counts": fold_counts if RUN_SCOPE == "FROZEN_DEVELOPMENT" else None,\n'
        '    "scope_interpretation": scope_interpretation, "excluded_primary": ["pancreas_290", "pancreas_291"],\n',
        description="formal-cohort provenance",
    )
    worker = replace_once(
        worker,
        '    reference = np.asanyarray(label.dataobj) == TARGET_LABEL\n'
        '    prediction = np.asanyarray(prediction_image.dataobj) > 0\n'
        '    if not prediction.any():\n',
        '    source_labels = np.asanyarray(label.dataobj)\n'
        '    reference = source_labels == TARGET_LABEL\n'
        '    tumour = source_labels == 2\n'
        '    prediction = np.asanyarray(prediction_image.dataobj) > 0\n'
        '    if not prediction.any():\n',
        description="source-label evaluation",
    )
    worker = replace_once(
        worker,
        '    fp, fn = prediction & ~reference, reference & ~prediction\n'
        '    row = {\n',
        '    fp, fn = prediction & ~reference, reference & ~prediction\n'
        '    prediction_over_source_background = prediction & (source_labels == 0)\n'
        '    prediction_over_source_tumour = prediction & tumour\n'
        '    row = {\n',
        description="error-volume calculation",
    )
    worker = replace_once(
        worker,
        '        "false_negative_volume_ml": float(fn.sum()) * voxel_ml,\n'
        '        "reference_volume_ml": float(reference.sum()) * voxel_ml,\n',
        '        "false_negative_volume_ml": float(fn.sum()) * voxel_ml,\n'
        '        # Formal FP remains prediction outside approved label 1. The two\n'
        '        # components below make its interpretation transparent without\n'
        '        # changing the approved target or Dice calculation.\n'
        '        "prediction_over_source_background_ml": float(prediction_over_source_background.sum()) * voxel_ml,\n'
        '        "prediction_over_source_tumour_label2_ml": float(prediction_over_source_tumour.sum()) * voxel_ml,\n'
        '        "source_tumour_label2_volume_ml": float(tumour.sum()) * voxel_ml,\n'
        '        "reference_volume_ml": float(reference.sum()) * voxel_ml,\n',
        description="tumour-aware metrics",
    )
    worker = replace_once(
        worker,
        '    reference = np.asanyarray(label.dataobj) == TARGET_LABEL\n'
        '    pred = np.asanyarray(prediction.dataobj) > 0\n'
        '    z = int(np.argmax(np.logical_xor(reference, pred).sum(axis=(0, 1))))\n'
        '    lo, hi = np.percentile(ct[:, :, z], [1, 99])\n'
        '    overlay = np.zeros((*ct[:, :, z].T.shape, 4), dtype=float)\n'
        '    tp, fn, fp = (reference & pred)[:, :, z].T, (reference & ~pred)[:, :, z].T, (~reference & pred)[:, :, z].T\n'
        '    overlay[tp] = [1.0, 1.0, 0.0, 0.75]\n'
        '    overlay[fn] = [0.1, 0.3, 1.0, 0.85]\n'
        '    overlay[fp] = [1.0, 0.1, 0.1, 0.85]\n'
        '    fig, axis = plt.subplots(figsize=(6, 6))\n'
        '    axis.imshow(ct[:, :, z].T, cmap="gray", origin="lower", vmin=lo, vmax=hi)\n'
        '    axis.imshow(overlay, origin="lower")\n'
        '    axis.set_title(f"{case_id} | axial z={z} | yellow=TP, blue=FN, red=FP")\n',
        '    source_labels = np.asanyarray(label.dataobj)\n'
        '    reference = source_labels == TARGET_LABEL\n'
        '    tumour = source_labels == 2\n'
        '    pred = np.asanyarray(prediction.dataobj) > 0\n'
        '    z = int(np.argmax(np.logical_xor(reference, pred).sum(axis=(0, 1))))\n'
        '    lo, hi = np.percentile(ct[:, :, z], [1, 99])\n'
        '    overlay = np.zeros((*ct[:, :, z].T.shape, 4), dtype=float)\n'
        '    tp = (reference & pred)[:, :, z].T\n'
        '    fn = (reference & ~pred)[:, :, z].T\n'
        '    # Red is prediction over source background. Magenta is prediction\n'
        '    # over source tumour label 2: both are FP for the approved\n'
        '    # parenchyma target, but they have different anatomical meaning.\n'
        '    fp_background = (pred & (source_labels == 0))[:, :, z].T\n'
        '    prediction_over_tumour = (pred & tumour)[:, :, z].T\n'
        '    overlay[tp] = [1.0, 1.0, 0.0, 0.75]\n'
        '    overlay[fn] = [0.1, 0.3, 1.0, 0.85]\n'
        '    overlay[fp_background] = [1.0, 0.1, 0.1, 0.85]\n'
        '    overlay[prediction_over_tumour] = [1.0, 0.0, 1.0, 0.85]\n'
        '    fig, axis = plt.subplots(figsize=(6, 6))\n'
        '    axis.imshow(ct[:, :, z].T, cmap="gray", origin="lower", vmin=lo, vmax=hi)\n'
        '    axis.imshow(overlay, origin="lower")\n'
        '    axis.set_title(f"{case_id} | axial z={z} | yellow=TP, blue=FN, red=background FP, magenta=tumour overlap")\n',
        description="tumour-aware visual QC",
    )
    worker = replace_once(
        worker,
        'print(f"\\nEND-TO-END PASS. All run artifacts are in: {OUTPUT_ROOT}")',
        '''# Package review material only. Predictions remain available in the Kaggle
# output directory, but are deliberately not duplicated into this small bundle.
EVIDENCE_ROOT = OUTPUT_ROOT / "formal_evidence_bundle"
# A verified resume reuses immutable predictions, then rebuilds only this
# derived review package from the current complete results. It never touches
# the raw Kaggle input or replaces a prediction with a different configuration.
if EVIDENCE_ROOT.exists():
    shutil.rmtree(EVIDENCE_ROOT)
EVIDENCE_ROOT.mkdir()
for artifact_name in (
    "summary.json", "run_provenance.json", "environment.json", "run_configuration.json",
    "preflight_validated_cases.csv", "preflight_errors.csv", "per_case_results.csv",
):
    artifact = OUTPUT_ROOT / artifact_name
    if artifact.is_file():
        shutil.copy2(artifact, EVIDENCE_ROOT / artifact.name)
for qc_image in OUTPUT_ROOT.glob("qc_*_worst_error_slice.png"):
    shutil.copy2(qc_image, EVIDENCE_ROOT / qc_image.name)
registry_row = {
    "run_id": RUN_ID, "date": datetime.now(timezone.utc).date().isoformat(),
    "owner": "PanSegAI execution team", "purpose": "Formal frozen-development TotalSegmentator comparator",
    "status": "FORMAL_DEVELOPMENT_COMPARATOR", "model_backend": "TotalSegmentator",
    "model_version": ENVIRONMENT["totalsegmentator_version"], "git_commit": "NOT_APPLICABLE_KAGGLE_STANDALONE",
    "environment": str(OUTPUT_ROOT / "environment.json"), "hardware_runtime": ENVIRONMENT.get("gpu_name") or "GPU required",
    "seed": "NOT_APPLICABLE_PRETRAINED_COMPARATOR", "data_manifest_version": "msd_task07_ct_split_frozen_v1",
    "case_manifest_path": str(SPLIT_PATH), "target_mapping_version": "pansegai_pancreas_parenchyma_ct_v1",
    "duplicate_policy_version": "msd_dup_001_exclude_group_primary_v1", "preprocessing_version": "TotalSegmentator standard-resolution upstream preprocessing",
    "prediction_path": str(PREDICTION_ROOT), "evaluation_command": "embedded formal notebook evaluator",
    "evaluator_version": "evaluation_v1-compatible", "evaluation_artifact_path": str(OUTPUT_ROOT),
    "deviation_id": "", "notes": "223 frozen development cases only; locked internal test and AMOS were not opened.",
}
pd.DataFrame([registry_row]).to_csv(OUTPUT_ROOT / "run_registry_candidate_row.csv", index=False)
shutil.copy2(OUTPUT_ROOT / "run_registry_candidate_row.csv", EVIDENCE_ROOT / "run_registry_candidate_row.csv")
bundle_path = shutil.make_archive(str(OUTPUT_ROOT / "formal_evidence_bundle"), "zip", EVIDENCE_ROOT)
print(f"FORMAL EVIDENCE BUNDLE: {bundle_path}")
print(f"\\nEND-TO-END PASS. All {len(selected_ids)} development cases completed.")''',
        description="terminal success message",
    )
    notebook["cells"][3]["source"] = worker.splitlines(keepends=True)
    notebook.setdefault("metadata", {}).setdefault("pansegai", {}).update(
        {
            "purpose": "W7-05 formal TotalSegmentator frozen-development comparator",
            "source_notebook": "code-review/haley/cp-totalsegmentator-3.ipynb",
            "run_scope": "FROZEN_DEVELOPMENT",
        }
    )
    TARGET.write_text(json.dumps(notebook, indent=1) + "\n")
    print(TARGET)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
