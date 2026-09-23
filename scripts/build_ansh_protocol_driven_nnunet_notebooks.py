#!/usr/bin/env python3
"""Create the protocol-driven Kaggle nnU-Net notebooks used by PanSegAI.

The notebooks are deliberately generated from one small, reviewable source so
their data-contract checks cannot drift between preprocessing, training, and
OOF evaluation.  They are written to ``Project/code-review/ansh`` because that
is the team's shared review area, rather than altering historical notebooks.
"""
from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT.parent / "code-review" / "ansh"


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict], *, title: str) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "pansegai": {
                "status": "FORMAL_PROTOCOL_DRIVEN_V1",
                "title": title,
                "kaggle_input_contract": "development-only MSD source + exactly one frozen target protocol + canonical fingerprints",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


COMMON = r'''
from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

# The environment overrides are used only by the synthetic CI smoke test. In
# Kaggle they are absent, so these remain the normal read-only input and
# writable working paths.
KAGGLE_INPUT = Path(os.environ.get("PANSEGAI_KAGGLE_INPUT", "/kaggle/input"))
WORK_ROOT = Path(os.environ.get("PANSEGAI_WORK_ROOT", "/kaggle/working/pansegai_nnunet"))
WORK_ROOT.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def materialise_matching_zip(pattern: str, destination: Path) -> list[Path]:
    """Extract only a uniquely identifiable attached archive when required."""
    # Kaggle lower-cases some dataset/resource directory and archive names.
    # Match the *filename* case-insensitively so an unchanged archive is not
    # rejected merely because its Kaggle attachment slug differs in case.
    archives = sorted(
        path for path in KAGGLE_INPUT.rglob("*.zip")
        if fnmatch.fnmatch(path.name.lower(), pattern.lower())
    )
    if not archives:
        return []
    if len(archives) != 1:
        raise RuntimeError(f"Expected one {pattern!r} archive, found: {archives}")
    archive = archives[0]
    marker = destination / f".{archive.name}.complete"
    if not marker.exists():
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as contents:
            unsafe = [name for name in contents.namelist() if Path(name).is_absolute() or ".." in Path(name).parts]
            if unsafe:
                raise RuntimeError("Refusing archive with an unsafe member path")
            contents.extractall(destination)
        marker.write_text(sha256_file(archive) + "\n", encoding="utf-8")
    return [destination]


def discover_protocol() -> tuple[Path, dict, list[dict[str, str]]]:
    """Resolve exactly one frozen target protocol and validate its complete split."""
    roots = {path.parent for path in KAGGLE_INPUT.rglob("provenance.json")}
    roots.update(path.parent for root in materialise_matching_zip("*protocol*.zip", WORK_ROOT / "attached_protocol") for path in root.rglob("provenance.json"))
    candidates = []
    for root in sorted(roots):
        manifest, provenance = root / "manifest.csv", root / "provenance.json"
        if not manifest.is_file() or not provenance.is_file():
            continue
        try:
            details, rows = json.loads(provenance.read_text(encoding="utf-8")), read_csv(manifest)
        except (json.JSONDecodeError, OSError, csv.Error):
            continue
        roles = Counter(row.get("role") for row in rows)
        if details.get("freeze_status") == "FROZEN" and len(rows) == 279 and roles == {"development": 223, "internal_test": 56}:
            candidates.append((root, details, rows))
    if len(candidates) != 1:
        raise RuntimeError("Attach exactly one frozen target protocol. Found: " + ", ".join(str(item[0]) for item in candidates))
    root, details, rows = candidates[0]
    mapping = details.get("target_mapping")
    if set(mapping or {}) != {"0", "1", "2"} or any(value not in {0, 1, 2} for value in mapping.values()):
        raise RuntimeError("Protocol target_mapping must define source labels 0, 1, and 2 using outputs 0, 1, or 2.")
    development = [row for row in rows if row["role"] == "development"]
    folds = Counter(row.get("cv_fold") for row in development)
    if folds != {"0": 75, "1": 74, "2": 74}:
        raise RuntimeError(f"Frozen folds are invalid: {folds}")
    return root, details, rows


def split_final(rows: list[dict[str, str]]) -> list[dict[str, list[str]]]:
    development = [row for row in rows if row["role"] == "development"]
    ids = {row["case_id"] for row in development}
    return [
        {"train": sorted(ids - {row["case_id"] for row in development if row["cv_fold"] == str(fold)}),
         "val": sorted(row["case_id"] for row in development if row["cv_fold"] == str(fold))}
        for fold in range(3)
    ]
'''


PREPROCESS = COMMON + r'''
from importlib import metadata

import nibabel as nib
import numpy as np
from nibabel.affines import voxel_sizes


def geometry_digest(image: nib.spatialimages.SpatialImage) -> str:
    payload = {
        "shape": [int(value) for value in image.shape],
        "spacing_mm": [round(float(value), 6) for value in voxel_sizes(image.affine)[:3]],
        "orientation": list(nib.aff2axcodes(image.affine)),
        "affine_rounded_6dp": np.round(np.asarray(image.affine, dtype=np.float64), 6).tolist(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def nifti_content_hash(image: nib.spatialimages.SpatialImage, kind: str) -> str:
    if len(image.shape) != 3:
        raise RuntimeError(f"Expected a 3-D {kind} NIfTI, found {image.shape}")
    dtype = "<f4" if kind == "image" else "<i2"
    digest = hashlib.sha256()
    digest.update(f"PANSEGAI_NIFTI_CONTENT_HASH_V1|{kind}|shape={tuple(int(x) for x in image.shape)}|".encode())
    volume = np.asarray(image.dataobj, dtype=dtype, order="C")
    if kind == "image" and not np.isfinite(volume).all():
        raise RuntimeError("CT contains NaN/Inf")
    for z_index in range(image.shape[2]):
        digest.update(np.asarray(volume[:, :, z_index], dtype=dtype, order="C").tobytes(order="C"))
    return digest.hexdigest()


def discover_fingerprints() -> dict[str, dict[str, str]]:
    candidates = list(KAGGLE_INPUT.rglob("canonical_source_fingerprints.csv"))
    for extracted in materialise_matching_zip("*fingerprint*.zip", WORK_ROOT / "attached_fingerprints"):
        candidates.extend(extracted.rglob("canonical_source_fingerprints.csv"))
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise RuntimeError("Attach exactly one canonical fingerprint package. Found: " + ", ".join(map(str, candidates)))
    rows = read_csv(candidates[0])
    if len(rows) != 279 or len({row.get("case_id") for row in rows}) != 279:
        raise RuntimeError("Canonical fingerprint package is incomplete.")
    return {row["case_id"]: row for row in rows}


def discover_raw_source(expected_ids: set[str]) -> Path:
    """Select only an exact 223-pair development source; never a 281-case raw set."""
    roots = set()
    for images_dir in KAGGLE_INPUT.rglob("imagesTr"):
        if (images_dir.parent / "labelsTr").is_dir():
            roots.add(images_dir.parent)
    for extracted in materialise_matching_zip("*DevOnly*.zip", WORK_ROOT / "attached_development_source"):
        for images_dir in extracted.rglob("imagesTr"):
            if (images_dir.parent / "labelsTr").is_dir():
                roots.add(images_dir.parent)
    valid = []
    for root in sorted(roots):
        # MSD source images use ``case_id.nii.gz`` while nnU-Net input images
        # use ``case_id_0000.nii.gz``. Accept only either of these well-known
        # forms and normalise their identifiers for source selection.
        image_ids = {
            path.name.removesuffix(".nii.gz").removesuffix("_0000")
            for path in (root / "imagesTr").glob("*.nii.gz")
        }
        label_ids = {path.name.removesuffix(".nii.gz") for path in (root / "labelsTr").glob("*.nii.gz")}
        if image_ids == label_ids == expected_ids:
            valid.append(root)
    if len(valid) != 1:
        raise RuntimeError("Attach one exact 223-case development-only source. Candidates: " + ", ".join(map(str, valid)))
    return valid[0]


def source_image_path(raw_root: Path, case_id: str) -> Path:
    """Resolve raw MSD or already-channelled image naming without guessing."""
    for name in (f"{case_id}.nii.gz", f"{case_id}_0000.nii.gz"):
        candidate = raw_root / "imagesTr" / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing image for {case_id} under {raw_root / 'imagesTr'}")


print("Attached Kaggle input inventory:")
for path in sorted(KAGGLE_INPUT.iterdir()):
    kind = "directory" if path.is_dir() else f"file ({path.stat().st_size / 2**20:.1f} MiB)"
    print(f"- {path.name}: {kind}")

protocol_root, protocol, manifest_rows = discover_protocol()
development_rows = [row for row in manifest_rows if row["role"] == "development"]
development_ids = {row["case_id"] for row in development_rows}
fingerprints = discover_fingerprints()
raw_root = discover_raw_source(development_ids)
mapping = {int(source): int(target) for source, target in protocol["target_mapping"].items()}
target_version = protocol["target_mapping_version"]
manifest_hash = sha256_file(protocol_root / "manifest.csv")
run_id = hashlib.sha256(f"{manifest_hash}:{target_version}".encode()).hexdigest()[:12]
dataset_name = "Dataset901_MSDTask07CT"
run_root = WORK_ROOT / f"{target_version}_{run_id}"
raw_out_root = run_root / "nnUNet_raw"
prepared_root = raw_out_root / dataset_name
preprocessed_root = run_root / "nnUNet_preprocessed"
results_root = run_root / "nnUNet_results"
evidence_root = run_root / "evidence"
for directory in (prepared_root / "imagesTr", prepared_root / "labelsTr", preprocessed_root, results_root, evidence_root):
    directory.mkdir(parents=True, exist_ok=True)

print("FORMAL DEVELOPMENT-ONLY nnU-Net preprocessing")
print("Protocol:", protocol_root)
print("Target version:", target_version)
print("Mapping:", mapping)
print("Raw source:", raw_root)
print("Development cases:", len(development_ids))
'''

PREPROCESS_VERIFY = r'''
# Verify source identity before deriving anything. Raw byte hashes are preferred;
# content+geometry fingerprints are the only permitted fallback for harmless
# gzip/container repackaging. Neither route permits membership changes.
source_binding = []
for index, row in enumerate(sorted(development_rows, key=lambda item: item["case_id"]), start=1):
    case_id = row["case_id"]
    image_path = source_image_path(raw_root, case_id)
    label_path = raw_root / "labelsTr" / f"{case_id}.nii.gz"
    if not image_path.is_file() or not label_path.is_file():
        raise RuntimeError(f"Missing required development pair: {case_id}")
    byte_match = sha256_file(image_path) == row["image_sha256"] and sha256_file(label_path) == row["mask_sha256"]
    if byte_match:
        identity = "RAW_BYTE_SHA256_MATCH"
    else:
        reference = fingerprints.get(case_id)
        image, label = nib.load(str(image_path)), nib.load(str(label_path))
        geometry_ok = image.shape == label.shape and np.allclose(image.affine, label.affine, rtol=0.0, atol=1e-5)
        content_ok = reference is not None and geometry_ok and (
            nifti_content_hash(image, "image") == reference["image_content_hash"] and
            nifti_content_hash(label, "mask") == reference["mask_content_hash"] and
            geometry_digest(image) == reference["image_geometry_digest"] and
            geometry_digest(label) == reference["mask_geometry_digest"]
        )
        if not content_ok:
            raise RuntimeError(f"Source identity failed for {case_id}; attach the canonical development data or stop for review.")
        identity = "CONTENT_AND_GEOMETRY_EQUIVALENT_REPACKAGING"
    source_binding.append({"case_id": case_id, "identity": identity})
    if index % 25 == 0 or index == len(development_rows):
        print(f"Verified {index}/{len(development_rows)} source pairs")

if {row["case_id"] for row in source_binding} != development_ids:
    raise RuntimeError("Source verification did not cover the exact development cohort.")
print("Source identity: PASS", Counter(row["identity"] for row in source_binding))
'''

PREPROCESS_DERIVE = r'''
# A versioned derivative is created; source NIfTIs under /kaggle/input remain read-only.
derivation_rows = []
for index, row in enumerate(sorted(development_rows, key=lambda item: item["case_id"]), start=1):
    case_id = row["case_id"]
    source_image = source_image_path(raw_root, case_id)
    source_label = raw_root / "labelsTr" / f"{case_id}.nii.gz"
    # The source package deliberately preserves MSD names. The *derived*
    # nnU-Net image gets the explicit single-channel ``_0000`` suffix.
    output_image = prepared_root / "imagesTr" / f"{case_id}_0000.nii.gz"
    output_label = prepared_root / "labelsTr" / source_label.name
    if not output_image.exists():
        shutil.copy2(source_image, output_image)
    elif sha256_file(output_image) != sha256_file(source_image):
        raise RuntimeError(f"Existing derived image differs from source: {case_id}")

    label_image = nib.load(str(source_label))
    source_values = np.asarray(label_image.dataobj, dtype=np.int16)
    unexpected = sorted(set(np.unique(source_values)) - set(mapping))
    if unexpected:
        raise RuntimeError(f"Unexpected source labels for {case_id}: {unexpected}")
    derived_values = np.zeros(source_values.shape, dtype=np.uint8)
    for source_label_value, target_label_value in mapping.items():
        derived_values[source_values == source_label_value] = target_label_value
    derived_image = nib.Nifti1Image(derived_values, label_image.affine, label_image.header)
    derived_image.set_data_dtype(np.uint8)
    if not output_label.exists():
        nib.save(derived_image, str(output_label))
    else:
        existing = nib.load(str(output_label))
        if not np.array_equal(np.asarray(existing.dataobj, dtype=np.uint8), derived_values) or not np.allclose(existing.affine, label_image.affine, rtol=0.0, atol=1e-5):
            raise RuntimeError(f"Existing derived label conflicts with frozen mapping: {case_id}")
    derivation_rows.append({
        "case_id": case_id,
        "source_image_sha256": sha256_file(source_image),
        "source_label_sha256": sha256_file(source_label),
        "derived_image_sha256": sha256_file(output_image),
        "derived_label_sha256": sha256_file(output_label),
        "target_mapping_version": target_version,
    })
    if index % 25 == 0 or index == len(development_rows):
        print(f"Derived {index}/{len(development_rows)} nnU-Net label pairs")

labels = ({"background": 0, "pancreas_or_tumour_union": 1}
          if set(mapping.values()) <= {0, 1}
          else {"background": 0, "pancreas": 1, "tumour": 2})
dataset_json = {
    "channel_names": {"0": "CT"}, "labels": labels,
    "numTraining": len(development_ids), "file_ending": ".nii.gz",
    "dataset_name": dataset_name, "description": f"Frozen MSD Task07 CT development derivative: {target_version}",
}
(prepared_root / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")
splits = split_final(manifest_rows)
(preprocessed_root / dataset_name).mkdir(parents=True, exist_ok=True)
(preprocessed_root / dataset_name / "splits_final.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
with (evidence_root / "derived_dataset_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(derivation_rows[0])); writer.writeheader(); writer.writerows(derivation_rows)
print("Derived dataset: PASS", prepared_root)
'''

PREPROCESS_NNUNET = r'''
# Install the pinned nnU-Net version in the Kaggle session. Internet must be
# enabled for a first-run install; package versions are recorded in the contract.
install = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "nnunetv2==2.8.1"]
result = subprocess.run(install, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(evidence_root / "nnunet_install.log").write_text(result.stdout, encoding="utf-8")
if result.returncode:
    raise RuntimeError("nnU-Net installation failed; enable Kaggle Internet and read evidence/nnunet_install.log")
os.environ.update({"nnUNet_raw": str(raw_out_root), "nnUNet_preprocessed": str(preprocessed_root), "nnUNet_results": str(results_root)})
fingerprint = preprocessed_root / dataset_name / "dataset_fingerprint.json"
plans = preprocessed_root / dataset_name / "nnUNetPlans.json"
configuration = preprocessed_root / dataset_name / "nnUNetPlans_3d_fullres"

def run_once(command: list[str], required: Path, log_name: str) -> None:
    if required.exists():
        print(f"Reusing verified existing output: {required}")
        return
    completed = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ.copy())
    (evidence_root / log_name).write_text(completed.stdout, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"Command failed: {' '.join(command)}; see {log_name}")
    if not required.exists():
        raise RuntimeError(f"Command completed but expected output is missing: {required}")

run_once(["nnUNetv2_extract_fingerprint", "-d", "901", "-np", "4", "--verify_dataset_integrity", "--no_pbar"], fingerprint, "fingerprint.log")
run_once(["nnUNetv2_plan_experiment", "-d", "901"], plans, "planning.log")
run_once(["nnUNetv2_preprocess", "-d", "901", "-c", "3d_fullres", "-np", "2"], configuration, "preprocess.log")

data_ids = {path.name.removesuffix(".b2nd") for path in configuration.glob("*.b2nd") if not path.name.endswith("_seg.b2nd")}
seg_ids = {path.name.removesuffix("_seg.b2nd") for path in configuration.glob("*_seg.b2nd")}
pkl_ids = {path.name.removesuffix(".pkl") for path in configuration.glob("*.pkl")}
if not (data_ids == seg_ids == pkl_ids == development_ids):
    raise RuntimeError("Preprocessed output does not contain exactly the frozen development cohort.")
contract = {
    "status": "PASS", "run_scope": "FROZEN_DEVELOPMENT_ONLY", "dataset_name": dataset_name,
    "target_mapping_version": target_version, "target_mapping": mapping,
    "frozen_manifest_sha256": manifest_hash, "protocol_path_at_run": str(protocol_root),
    "development_case_count": len(development_ids), "locked_internal_test_case_count": 56,
    "fold_validation_counts": {str(index): len(split["val"]) for index, split in enumerate(splits)},
    "source_identity_counts": dict(Counter(row["identity"] for row in source_binding)),
    "nnunetv2_version": metadata.version("nnunetv2"),
    "raw_data_policy": "Derived labels only; attached raw source files were never modified.",
    "created_at_utc": datetime.now(UTC).isoformat(),
}
(run_root / "run_contract.json").write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
(run_root / "README.md").write_text(
    "# PanSegAI protocol-derived nnU-Net preprocessing output\n\n"
    "Attach this saved Kaggle output together with the same frozen protocol to the training notebook. "
    "It contains only the 223 development cases and frozen three-fold assignments; it contains no locked test data.\n",
    encoding="utf-8",
)
print("\nPREPROCESSING STATUS: PASS")
print("Save this Kaggle output as a dataset, then attach it with the SAME frozen protocol to the fold-training notebook.")
print(json.dumps(contract, indent=2))
'''


TRAIN = COMMON + r'''
from importlib import metadata

CONFIGURATION = "3d_fullres"
TRAINER = "nnUNetTrainer"  # Standard nnU-Net baseline; no unapproved custom loss or augmentation.
# This is one coherent OOF training job: each fold trains independently and
# writes into the same parent directory. A completed fold is reused safely if
# the Kaggle session is resumed, so already completed work is never discarded.
FOLDS = (0, 1, 2)

if not shutil.which("nvidia-smi"):
    raise RuntimeError("This notebook needs a Kaggle GPU accelerator. Enable GPU, then Save & Run All again.")
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True, capture_output=True)
if gpu.returncode:
    raise RuntimeError("Kaggle GPU is not available.")
print("GPU:", gpu.stdout.strip())

protocol_root, protocol, manifest_rows = discover_protocol()
manifest_hash = sha256_file(protocol_root / "manifest.csv")
target_version = protocol["target_mapping_version"]
contracts = sorted(KAGGLE_INPUT.rglob("run_contract.json"))
if len(contracts) != 1:
    raise RuntimeError("Attach exactly one saved preprocessing output containing run_contract.json. Found: " + ", ".join(map(str, contracts)))
contract_path = contracts[0]
contract = json.loads(contract_path.read_text(encoding="utf-8"))
if contract.get("status") != "PASS" or contract.get("run_scope") != "FROZEN_DEVELOPMENT_ONLY":
    raise RuntimeError("Attached preprocessing output is not a passing development-only artifact.")
if contract.get("frozen_manifest_sha256") != manifest_hash or contract.get("target_mapping_version") != target_version:
    raise RuntimeError("Protocol/preprocessing mismatch: do not mix target definitions or frozen manifests.")
dataset_name = contract["dataset_name"]
preprocessed_root = contract_path.parent / "nnUNet_preprocessed"
raw_root = contract_path.parent / "nnUNet_raw"
dataset_root = preprocessed_root / dataset_name
required = [dataset_root / "dataset.json", dataset_root / "dataset_fingerprint.json", dataset_root / "nnUNetPlans.json", dataset_root / "splits_final.json", dataset_root / "nnUNetPlans_3d_fullres"]
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise RuntimeError("Incomplete preprocessing attachment: " + ", ".join(missing))
expected_splits = split_final(manifest_rows)
actual_splits = json.loads((dataset_root / "splits_final.json").read_text(encoding="utf-8"))
if actual_splits != expected_splits:
    raise RuntimeError("Preprocessing split file differs from the frozen protocol.")
development_ids = {row["case_id"] for row in manifest_rows if row["role"] == "development"}
config = dataset_root / "nnUNetPlans_3d_fullres"
ids = {path.name.removesuffix(".b2nd") for path in config.glob("*.b2nd") if not path.name.endswith("_seg.b2nd")}
if ids != development_ids:
    raise RuntimeError("Training arrays do not equal the exact frozen development cohort.")
print("Training preflight: PASS")
print("Target:", target_version)
for fold in FOLDS:
    print(f"Fold {fold}: train={len(expected_splits[fold]['train'])}, validation={len(expected_splits[fold]['val'])}")
'''

TRAIN_RUN = r'''
# `nnUNetTrainer` is intentionally the standard baseline. Do not replace it
# with a custom loss, augmentation, or shortened trainer until a development
# OOF failure pattern has been documented and an intervention is approved.
install = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "nnunetv2==2.8.1"]
completed = subprocess.run(install, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
if completed.returncode:
    raise RuntimeError("nnU-Net installation failed. Enable Kaggle Internet and rerun.")

results_root = Path("/kaggle/working/pansegai_nnunet_training") / target_version
results_root.mkdir(parents=True, exist_ok=True)
os.environ.update({"nnUNet_raw": str(raw_root), "nnUNet_preprocessed": str(preprocessed_root), "nnUNet_results": str(results_root)})
records = []
for fold in FOLDS:
    run_dir = results_root / dataset_name / f"{TRAINER}__nnUNetPlans__{CONFIGURATION}" / f"fold_{fold}"
    final_checkpoint = run_dir / "checkpoint_final.pth"
    latest_checkpoint = run_dir / "checkpoint_latest.pth"
    log_path = results_root / f"fold_{fold}_training.log"
    command = ["nnUNetv2_train", "901", CONFIGURATION, str(fold), "-tr", TRAINER, "-p", "nnUNetPlans"]
    if final_checkpoint.exists():
        print(f"Reusing completed matching fold {fold} output: {final_checkpoint}")
    else:
        if latest_checkpoint.exists():
            command.append("--c")
            print(f"Resuming interrupted fold {fold} from: {latest_checkpoint}")
        started = datetime.now(UTC).isoformat()
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"Started UTC: {started}\nCommand: {' '.join(command)}\n")
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
            assert process.stdout is not None
            for line in process.stdout:
                print(f"[fold {fold}] {line}", end="")
                log.write(line); log.flush()
            code = process.wait()
        if code:
            raise RuntimeError(f"Fold {fold} training failed; completed fold outputs are preserved. Inspect {log_path}")
    if not final_checkpoint.exists():
        raise RuntimeError(f"Fold {fold} exited without checkpoint_final.pth.")
    record = {
        "status": "PASS", "run_scope": "FROZEN_DEVELOPMENT_OOF", "fold": fold,
        "target_mapping_version": target_version, "frozen_manifest_sha256": manifest_hash,
        "trainer": TRAINER, "configuration": CONFIGURATION,
        "train_case_count": len(expected_splits[fold]["train"]), "validation_case_count": len(expected_splits[fold]["val"]),
        "nnunetv2_version": metadata.version("nnunetv2"), "checkpoint": str(final_checkpoint.relative_to(results_root)),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    (results_root / f"fold_{fold}_run_contract.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    records.append(record)

bundle = {
    "status": "PASS", "run_scope": "FROZEN_DEVELOPMENT_OOF", "target_mapping_version": target_version,
    "frozen_manifest_sha256": manifest_hash, "completed_folds": [record["fold"] for record in records],
    "fold_contracts": [f"fold_{record['fold']}_run_contract.json" for record in records],
    "created_at_utc": datetime.now(UTC).isoformat(),
}
(results_root / "oof_training_bundle_contract.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
print("\nTHREE-FOLD TRAINING STATUS: PASS")
print("Save this one parent Kaggle output. It contains folds 0, 1, and 2 and can be attached directly to OOF evaluation.")
print(json.dumps(bundle, indent=2))
'''


EVALUATE = COMMON + r'''
import nibabel as nib
import numpy as np

protocol_root, protocol, manifest_rows = discover_protocol()
target_version = protocol["target_mapping_version"]
manifest_hash = sha256_file(protocol_root / "manifest.csv")
expected_splits = split_final(manifest_rows)
development_by_id = {row["case_id"]: row for row in manifest_rows if row["role"] == "development"}

# Attach the saved preprocessing output plus the three separately saved fold
# outputs. The evaluator rejects any missing or duplicated OOF case before it
# reads a reference NIfTI.
preprocess_contracts = sorted(KAGGLE_INPUT.rglob("run_contract.json"))
if len(preprocess_contracts) != 1:
    raise RuntimeError("Attach exactly one preprocessing output.")
preprocess_root = preprocess_contracts[0].parent
preprocess_contract = json.loads(preprocess_contracts[0].read_text())
if preprocess_contract.get("frozen_manifest_sha256") != manifest_hash or preprocess_contract.get("target_mapping_version") != target_version:
    raise RuntimeError("Preprocessing/protocol mismatch.")
dataset_name = preprocess_contract["dataset_name"]
raw_dataset = preprocess_root / "nnUNet_raw" / dataset_name
if not (raw_dataset / "labelsTr").is_dir():
    raise RuntimeError("The derived labels are missing from the preprocessing output.")
fold_contracts = sorted(KAGGLE_INPUT.rglob("fold_*_run_contract.json"))
by_fold = {}
for path in fold_contracts:
    record = json.loads(path.read_text())
    if record.get("status") != "PASS" or record.get("frozen_manifest_sha256") != manifest_hash or record.get("target_mapping_version") != target_version:
        raise RuntimeError(f"Invalid fold output: {path}")
    fold = int(record["fold"])
    if fold in by_fold:
        raise RuntimeError(f"Duplicate attached output for fold {fold}")
    by_fold[fold] = (path.parent, record)
if set(by_fold) != {0, 1, 2}:
    raise RuntimeError("Attach exactly one passing fold output for each of folds 0, 1, and 2.")
print("OOF preflight: PASS", {fold: record["validation_case_count"] for fold, (_, record) in by_fold.items()})
'''

EVALUATE_METRICS = r'''
def dice(prediction: np.ndarray, reference: np.ndarray, label: int) -> float:
    pred = prediction == label
    ref = reference == label
    size = int(pred.sum() + ref.sum())
    return 1.0 if size == 0 else (2.0 * float(np.logical_and(pred, ref).sum()) / size)


rows = []
seen = set()
for fold, (output_root, record) in sorted(by_fold.items()):
    validation_dir = output_root / dataset_name / f"{record['trainer']}__nnUNetPlans__{record['configuration']}" / f"fold_{fold}" / "validation"
    if not validation_dir.is_dir():
        raise RuntimeError(f"Validation predictions missing for fold {fold}: {validation_dir}")
    predictions = {path.name.removesuffix(".nii.gz"): path for path in validation_dir.glob("*.nii.gz")}
    expected = set(expected_splits[fold]["val"])
    if set(predictions) != expected:
        raise RuntimeError(f"Fold {fold} validation prediction mismatch: missing={sorted(expected-set(predictions))[:5]}, extra={sorted(set(predictions)-expected)[:5]}")
    for case_id, prediction_path in sorted(predictions.items()):
        if case_id in seen:
            raise RuntimeError(f"Duplicate OOF prediction: {case_id}")
        seen.add(case_id)
        reference_path = raw_dataset / "labelsTr" / f"{case_id}.nii.gz"
        prediction, reference = nib.load(str(prediction_path)), nib.load(str(reference_path))
        if prediction.shape != reference.shape or not np.allclose(prediction.affine, reference.affine, rtol=0.0, atol=1e-5):
            raise RuntimeError(f"Prediction/reference geometry mismatch: {case_id}")
        pred_values = np.asarray(prediction.dataobj, dtype=np.int16)
        ref_values = np.asarray(reference.dataobj, dtype=np.int16)
        labels = [1] if set(protocol["target_mapping"].values()) <= {0, 1} else [1, 2]
        result = {"case_id": case_id, "prediction_fold": fold, "target_mapping_version": target_version, "prediction_path": str(prediction_path)}
        for label in labels:
            result[f"dice_label_{label}"] = dice(pred_values, ref_values, label)
        result["dice_macro_foreground"] = float(np.mean([result[f"dice_label_{label}"] for label in labels]))
        rows.append(result)
if set(seen) != set(development_by_id):
    raise RuntimeError("OOF result set is incomplete or contains a non-development case.")

output = Path("/kaggle/working/pansegai_nnunet_oof") / target_version
output.mkdir(parents=True, exist_ok=True)
with (output / "oof_per_case_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
summary = {
    "status": "PASS", "run_scope": "FROZEN_DEVELOPMENT_OOF", "target_mapping_version": target_version,
    "frozen_manifest_sha256": manifest_hash, "case_count": len(rows),
    "fold_case_counts": dict(Counter(str(row["prediction_fold"]) for row in rows)),
    "mean_dice_macro_foreground": float(np.mean([row["dice_macro_foreground"] for row in rows])),
    "median_dice_macro_foreground": float(np.median([row["dice_macro_foreground"] for row in rows])),
    "created_at_utc": datetime.now(UTC).isoformat(),
}
(output / "oof_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("OOF EVALUATION STATUS: PASS")
print(json.dumps(summary, indent=2))
'''


def write_notebook(filename: str, content: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / filename).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    write_notebook("pansegai-nnunet-protocol-preprocess-v1.ipynb", notebook([
        markdown("# PanSegAI CT — protocol-driven nnU-Net preprocessing\n\n"
                 "**Purpose:** make a versioned derived nnU-Net dataset from the frozen 223-case development cohort, then fingerprint, plan, and preprocess it.\n\n"
                 "**Attach in Kaggle:** (1) `cp-MSDTask07-DevOnly-Union-v1`, (2) exactly one of the merged or original/unmerged frozen protocol packages, and (3) `pansegai_msd_task07_canonical_source_fingerprints_v1`.\n\n"
                 "It never reads the 56 locked internal-test cases and never changes the attached raw files."),
        code(PREPROCESS), code(PREPROCESS_VERIFY), code(PREPROCESS_DERIVE), code(PREPROCESS_NNUNET),
    ], title="PanSegAI CT protocol-driven preprocessing"))
    write_notebook("pansegai-nnunet-protocol-train-fold-v1.ipynb", notebook([
        markdown("# PanSegAI CT — protocol-driven nnU-Net fold training\n\n"
                 "**Purpose:** train all three standard nnU-Net baseline folds using the exact frozen development split.\n\n"
                 "**Attach in Kaggle:** one saved output from `pansegai-nnunet-protocol-preprocess-v1.ipynb` and the exact same frozen target protocol. Enable a GPU and Internet for the first package installation.\n\n"
                 "One Save & Run All session produces one parent result folder containing folds 0, 1, and 2. It never uses the locked internal test set."),
        code(TRAIN), code(TRAIN_RUN),
    ], title="PanSegAI CT protocol-driven fold training"))
    write_notebook("pansegai-nnunet-protocol-oof-evaluate-v1.ipynb", notebook([
        markdown("# PanSegAI CT — protocol-driven OOF evaluation\n\n"
                 "**Purpose:** aggregate exactly one held-out validation prediction per development case after all three folds have trained.\n\n"
                 "**Attach in Kaggle:** the same preprocessing output, the same frozen protocol, and exactly one saved result output for each of folds 0, 1, and 2. The notebook rejects missing, duplicate, locked-test, or wrong-fold predictions before calculating metrics."),
        code(EVALUATE), code(EVALUATE_METRICS),
    ], title="PanSegAI CT protocol-driven OOF evaluation"))

    review = "# Ansh notebook review — protocol-driven replacement\n\n"
    review += "## Formal notebooks to use now\n\n"
    review += "| Notebook | Purpose | Required Kaggle inputs | Output |\n| --- | --- | --- | --- |\n"
    review += "| `pansegai-nnunet-protocol-preprocess-v1.ipynb` | Verify source/protocol/fingerprints, derive labels, fingerprint, plan, and preprocess the exact 223 development cases. | Development-only source, exactly one merged/original protocol, shared fingerprint package. | Saved preprocessing artifact with `run_contract.json`. |\n"
    review += "| `pansegai-nnunet-protocol-train-fold-v1.ipynb` | Train all three standard nnU-Net folds sequentially with the frozen 148/75 or 149/74 assignments. | Matching preprocessing output + same protocol. | One parent result folder containing folds 0/1/2 and their contracts. |\n"
    review += "| `pansegai-nnunet-protocol-oof-evaluate-v1.ipynb` | Verify and aggregate the three held-out folds. | Matching preprocessing output + same protocol + the one parent three-fold training output. | OOF per-case metrics and summary. |\n\n"
    review += "## Historical notebooks retained for provenance — do not use for formal runs\n\n"
    review += "| Notebook | Review finding | Why it is not connected to the current contract |\n| --- | --- | --- |\n"
    review += "| `fork-of-pansegai-nnunet-preprocess-exploratory-dev.ipynb` | Exploratory duplicate of the older preprocessing lane. | Requires a five-part private tar, uses `Dataset901_PanSegAICTExploratory`, and records a pending pre-freeze target/split. |\n"
    review += "| `pansegai-nnunet-preprocess-artifacts-private.ipynb` | Older private preprocessing capture. | Same obsolete private-tar and pre-freeze assumptions; it stops on a repeat run because outputs must not already exist. |\n"
    review += "| `pansegai-ct-baseline-100-fold-0.ipynb` | Earlier 100-epoch baseline experiment. | Its title says fold 0 but its code selects fold 2; it hard-codes former Kaggle paths and a parenchyma-only target. |\n"
    review += "| `pansegai-nnunet-train-3d-fullres-fold0-dev.ipynb` | Incomplete preflight-only notebook. | Expects a retired `pansegai-msd-split-v1-confirmed` JSON package and does not launch training. |\n"
    review += "| `pansegai-ct-demo-inference.ipynb` | Monolithic experimental Tversky/demo notebook. | It contains old paths, a custom trainer, training, backup/download helpers, and a prior dataset contract in one notebook; it is not a reproducible formal evaluation workflow. |\n\n"
    review += "The historical notebooks are preserved unchanged for attribution and forensic traceability. The three replacements are the only notebooks that should be used with the current frozen merged/original protocols and canonical source-fingerprint package.\n"
    (OUTPUT_DIR / "README.md").write_text(review, encoding="utf-8")


if __name__ == "__main__":
    main()
