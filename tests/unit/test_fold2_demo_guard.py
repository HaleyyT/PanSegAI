"""Regression tests for the live fold-2 demo identity guard."""

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pansegai.inference.fold2 import (
    sha256_file,
    validate_fold2_demo_reference,
    validate_fold2_demo_request,
)


def _nifti(path: Path, value: int) -> Path:
    nib.save(nib.Nifti1Image(np.full((3, 3, 3), value, dtype=np.uint8), np.eye(4)), path)
    return path


def _guarded_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    image = _nifti(tmp_path / "ct.nii.gz", 10)
    reference = _nifti(tmp_path / "label.nii.gz", 1)
    model_root = tmp_path / "model"
    (model_root / "validation").mkdir(parents=True)
    _nifti(model_root / "validation" / "pancreas_004.nii.gz", 1)
    (model_root / "fold_2_run_contract.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "run_scope": "FROZEN_DEVELOPMENT_OOF_FOLD",
                "fold": 2,
                "target_mapping_version": "target_v1",
                "target_mapping": {"0":0,"1":1,"2":1},
                "validation_relative_path": "validation",
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "case_id",
                "role",
                "cv_fold",
                "target_mapping_version",
                "image_sha256",
                "mask_sha256",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "case_id": "pancreas_004",
                "role": "development",
                "cv_fold": "2",
                "target_mapping_version": "target_v1",
                "image_sha256": sha256_file(image),
                "mask_sha256": sha256_file(reference),
            }
        )
    contract_path = model_root / "fold_2_run_contract.json"
    contract = json.loads(contract_path.read_text())
    contract["frozen_manifest_sha256"] = sha256_file(manifest)
    contract_path.write_text(json.dumps(contract))
    return image, reference, model_root, manifest


def test_fold2_guard_accepts_matching_ct_and_reference(tmp_path: Path) -> None:
    image, reference, model_root, manifest = _guarded_fixture(tmp_path)

    verified = validate_fold2_demo_request(
        input_path=image,
        model_root=model_root,
        protocol_manifest=manifest,
        case_id="pancreas_004",
    )
    validate_fold2_demo_reference(reference, verified.manifest_row)


def test_fold2_guard_rejects_reference_from_another_case(tmp_path: Path) -> None:
    image, _reference, model_root, manifest = _guarded_fixture(tmp_path)
    wrong_reference = _nifti(tmp_path / "wrong_label.nii.gz", 2)
    verified = validate_fold2_demo_request(
        input_path=image,
        model_root=model_root,
        protocol_manifest=manifest,
        case_id="pancreas_004",
    )

    with pytest.raises(ValueError, match="Reference-label hash"):
        validate_fold2_demo_reference(wrong_reference, verified.manifest_row)


def test_rejects_modified_protocol_even_when_case_row_matches(tmp_path):
    image, _, model_root, manifest = _guarded_fixture(tmp_path)
    manifest.write_text(manifest.read_text() + '\n')
    with pytest.raises(ValueError, match='manifest hash'):
        validate_fold2_demo_request(input_path=image, model_root=model_root,
                                   protocol_manifest=manifest, case_id='pancreas_004')

@pytest.mark.parametrize('mapping',[{'0':0,'1':1,'2':0},{'0':0,'1':1,'2':2}])
def test_fold2_guard_rejects_unapproved_deployment_targets(tmp_path,mapping):
    image,reference,model,manifest=_guarded_fixture(tmp_path)
    p=model/'fold_2_run_contract.json';c=json.loads(p.read_text());c['target_mapping']=mapping;p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='agreed pancreas'):
        validate_fold2_demo_request(input_path=image,model_root=model,protocol_manifest=manifest,case_id='pancreas_004')
