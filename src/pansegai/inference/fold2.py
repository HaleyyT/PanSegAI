"""Shared safety checks for a single frozen-development fold-2 demonstration."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Fold2DemoContract:
    """Verified model contract and matching manifest row for one live case."""

    model_root: Path
    contract: dict[str, object]
    manifest_row: dict[str, str]


def sha256_file(path: Path) -> str:
    """Hash a NIfTI byte stream without loading model data."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_fold2_demo_request(
    *, input_path: Path, model_root: Path, protocol_manifest: Path, case_id: str
) -> Fold2DemoContract:
    """Reject mismatched target, case role/fold, source CT or model output.

    This intentionally permits only a known development case that has an
    existing fold-2 validation prediction. It keeps a client-demo run from
    silently opening locked data or calling a fold-2 training case “unseen”.
    """
    root = model_root.expanduser().resolve()
    contract_path = root / "fold_2_run_contract.json"
    if not contract_path.is_file():
        raise ValueError(f"nnU-Net model bundle lacks fold_2_run_contract.json: {contract_path}")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("status") != "PASS" or contract.get("run_scope") != "FROZEN_DEVELOPMENT_OOF_FOLD" or contract.get("fold") != 2:
        raise ValueError("nnU-Net bundle is not a passed frozen-development fold-2 run.")
    if contract.get('target_mapping') != {'0':0,'1':1,'2':1}:
        raise ValueError('CT deployment requires the agreed pancreas-plus-tumour union target.')
    validation = root / str(contract.get("validation_relative_path", "")) / f"{case_id}.nii.gz"
    if not validation.is_file():
        raise ValueError(f"{case_id} is not present among this fold-2 bundle's validation predictions.")
    if contract.get("frozen_manifest_sha256") != sha256_file(protocol_manifest.expanduser().resolve()):
        raise ValueError("Protocol manifest hash does not match the frozen model contract.")
    with protocol_manifest.expanduser().resolve().open(newline="", encoding="utf-8") as file:
        matches = [row for row in csv.DictReader(file) if row.get("case_id") == case_id]
    if len(matches) != 1:
        raise ValueError("Demo case must occur exactly once in the matching protocol manifest.")
    row = matches[0]
    if row.get("role") != "development" or row.get("cv_fold") != "2":
        raise ValueError("Demo case must be a development case held out by fold 2.")
    if row.get("target_mapping_version") != contract.get("target_mapping_version"):
        raise ValueError("Protocol target version does not match the nnU-Net checkpoint contract.")
    if row.get("image_sha256", "").lower() != sha256_file(input_path.expanduser().resolve()):
        raise ValueError("Input CT hash does not match the frozen manifest for this demo case.")
    return Fold2DemoContract(root, contract, row)


def validate_fold2_demo_reference(reference_path: Path, manifest_row: dict[str, str]) -> None:
    """Ensure an optional displayed reference is the frozen case's raw label.

    A Dice value is meaningful only when it uses the label paired with the
    uploaded CT in the protocol.  The target mapping may be applied to a
    temporary copy afterwards; this check always covers the original NIfTI.
    """
    expected = manifest_row.get("mask_sha256", "").lower()
    observed = sha256_file(reference_path.expanduser().resolve())
    if not expected or observed != expected:
        raise ValueError(
            "Reference-label hash does not match the frozen manifest for this demo case."
        )
