"""Static regression checks for the generated, protocol-driven Kaggle notebooks."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from scripts.build_msd_canonical_fingerprint_package import content_hash_3d, geometry_digest


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO_ROOT.parent / "code-review" / "ansh"
BUILDER = REPO_ROOT / "scripts" / "build_ansh_protocol_driven_nnunet_notebooks.py"


def _source(notebook: Path) -> str:
    content = json.loads(notebook.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell["source"])
        for cell in content["cells"]
        if cell["cell_type"] == "code"
    )


def test_protocol_driven_notebooks_are_valid_python_and_have_the_current_input_contract() -> None:
    subprocess.run([sys.executable, str(BUILDER)], check=True)
    notebooks = {
        "preprocess": NOTEBOOK_DIR / "pansegai-nnunet-protocol-preprocess-v1.ipynb",
        "train": NOTEBOOK_DIR / "pansegai-nnunet-protocol-train-fold-v1.ipynb",
        "evaluate": NOTEBOOK_DIR / "pansegai-nnunet-protocol-oof-evaluate-v1.ipynb",
    }
    for notebook in notebooks.values():
        assert notebook.is_file()
        ast.parse(_source(notebook), filename=str(notebook))
    preprocess = _source(notebooks["preprocess"])
    assert "canonical_source_fingerprints.csv" in preprocess
    assert "*DevOnly*.zip" in preprocess
    assert "locked_internal_test_case_count" in preprocess
    assert "Dataset901_PanSegAICTExploratory" not in preprocess
    train = _source(notebooks["train"])
    assert "run_contract.json" in train
    assert "splits_final.json" in train
    assert "nnUNetTrainer" in train
    assert "FOLDS = (0, 1, 2)" in train
    assert "oof_training_bundle_contract.json" in train
    evaluate = _source(notebooks["evaluate"])
    assert "Duplicate OOF prediction" in evaluate
    assert "wrong-fold" in notebooks["evaluate"].read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("target_version", "mapping", "expected_labels", "expected_values", "source_representation"),
    [
        ("pansegai_pancreas_tumour_union_ct_v1", {"0": 0, "1": 1, "2": 1}, {"background": 0, "pancreas_or_tumour_union": 1}, {0, 1}, "directory"),
        ("msd_task07_multiclass_ct_v1", {"0": 0, "1": 1, "2": 2}, {"background": 0, "pancreas": 1, "tumour": 2}, {0, 1, 2}, "lowercase_zip"),
    ],
)
def test_preprocessing_notebook_smoke_binds_a_frozen_protocol_and_derives_223_cases(
    tmp_path: Path, monkeypatch, target_version: str, mapping: dict[str, int], expected_labels: dict[str, int], expected_values: set[int], source_representation: str,
) -> None:
    """Exercise source resolution + content guard + target derivation without nnU-Net/GPU."""
    subprocess.run([sys.executable, str(BUILDER)], check=True)
    kaggle_input, work = tmp_path / "input", tmp_path / "working"
    raw = kaggle_input / "cp-MSDTask07-DevOnly-Union-v1"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir()
    protocol = kaggle_input / "pansegai_msd_ct_tumour_merged_protocol_v1"
    protocol.mkdir()
    fingerprints = kaggle_input / "pansegai_msd_task07_canonical_source_fingerprints_v1"
    fingerprints.mkdir()

    rows, fingerprint_rows = [], []
    affine = np.diag([1.0, 1.0, 2.5, 1.0])
    for index in range(279):
        case_id = f"pancreas_{index:03d}"
        role = "development" if index < 223 else "internal_test"
        row = {"case_id": case_id, "role": role, "cv_fold": str(index % 3) if role == "development" else ""}
        if role == "development":
            image_path = raw / "imagesTr" / f"{case_id}.nii.gz"
            label_path = raw / "labelsTr" / f"{case_id}.nii.gz"
            image = nib.Nifti1Image(np.full((2, 2, 2), index, dtype=np.float32), affine)
            label = nib.Nifti1Image(np.array([[[0, 1], [2, 0]], [[1, 2], [0, 0]]], dtype=np.uint8), affine)
            nib.save(image, image_path); nib.save(label, label_path)
            row["image_sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
            row["mask_sha256"] = hashlib.sha256(label_path.read_bytes()).hexdigest()
            fingerprint_rows.append({
                "case_id": case_id, "image_content_hash": content_hash_3d(image, "image"),
                "mask_content_hash": content_hash_3d(label, "mask"),
                "image_geometry_digest": geometry_digest(image), "mask_geometry_digest": geometry_digest(label),
            })
        else:
            row["image_sha256"] = "locked"; row["mask_sha256"] = "locked"
            fingerprint_rows.append({"case_id": case_id, "image_content_hash": "locked", "mask_content_hash": "locked", "image_geometry_digest": "locked", "mask_geometry_digest": "locked"})
        rows.append(row)
    with (protocol / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (protocol / "provenance.json").write_text(json.dumps({
        "freeze_status": "FROZEN", "target_mapping_version": target_version,
        "target_mapping": mapping,
    }))
    with (fingerprints / "canonical_source_fingerprints.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fingerprint_rows[0])); writer.writeheader(); writer.writerows(fingerprint_rows)
    if source_representation == "lowercase_zip":
        archive = kaggle_input / "cp-msdtask07-devonly-union-v1.zip"
        with zipfile.ZipFile(archive, "w") as contents:
            for path in raw.rglob("*"):
                if path.is_file():
                    contents.write(path, path.relative_to(kaggle_input))
        shutil.rmtree(raw)

    notebook = json.loads((NOTEBOOK_DIR / "pansegai-nnunet-protocol-preprocess-v1.ipynb").read_text())
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    monkeypatch.setenv("PANSEGAI_KAGGLE_INPUT", str(kaggle_input))
    monkeypatch.setenv("PANSEGAI_WORK_ROOT", str(work))
    scope: dict[str, object] = {"__name__": "__smoke__"}
    for cell in cells[:3]:
        exec(compile(cell, "generated_preprocess_smoke", "exec"), scope)

    prepared_roots = list(work.glob("*/nnUNet_raw/Dataset901_MSDTask07CT"))
    assert len(prepared_roots) == 1
    prepared = prepared_roots[0]
    assert len(list((prepared / "imagesTr").glob("*_0000.nii.gz"))) == 223
    assert len(list((prepared / "labelsTr").glob("*.nii.gz"))) == 223
    assert set(np.unique(np.asarray(nib.load(str(prepared / "labelsTr/pancreas_000.nii.gz")).dataobj))) == expected_values
    assert json.loads((prepared / "dataset.json").read_text())["labels"] == expected_labels
