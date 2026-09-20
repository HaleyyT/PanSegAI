"""Validated nnU-Net model-bundle and OOF case contracts.

The model bundle is deliberately stricter than a checkpoint path. It binds the
trained weights to the dataset, plans, split, target definition and provenance
needed to explain a live result. No model output is inspected while validating
these controls.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TARGET_VERSION = "pansegai_pancreas_parenchyma_ct_v1"
TARGET_MAPPING = {"0": 0, "1": 1, "2": 0}
FORMAL_MANIFEST_STATUSES = {"FROZEN_V1", "MSD_TASK07_CT_SPLIT_FROZEN_V1"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_artifact(root: Path, value: str, label: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        raise ValueError(f"{label} path must be relative to model_bundle.json")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{label} path escapes the model bundle directory")
    return resolved


def _verified_artifact(root: Path, item: Any, label: str) -> Path:
    if not isinstance(item, dict) or not str(item.get("path", "")).strip():
        raise ValueError(f"Model bundle is missing {label}.path")
    expected = str(item.get("sha256", "")).lower()
    if len(expected) != 64:
        raise ValueError(f"Model bundle is missing a valid {label}.sha256")
    path = _relative_artifact(root, str(item["path"]), label)
    if not path.is_file():
        raise ValueError(f"Model bundle artifact does not exist: {label}: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"Model bundle hash mismatch for {label}: expected {expected}, got {observed}")
    return path


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    case_ids = [str(row.get("case_id", "")).strip() for row in rows]
    if not rows or any(not case_id for case_id in case_ids) or len(case_ids) != len(set(case_ids)):
        raise ValueError("Split manifest must contain unique, non-empty case_id values")
    return rows


def _validate_splits(rows: list[dict[str, str]], splits_path: Path) -> dict[str, int]:
    try:
        splits = json.loads(splits_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read splits_final.json: {exc}") from exc
    if not isinstance(splits, list) or len(splits) != 3:
        raise ValueError("splits_final.json must contain exactly three folds")

    development = {row["case_id"]: row for row in rows if row.get("role") == "development"}
    internal = {row["case_id"] for row in rows if row.get("role") == "internal_test"}
    roles = {str(row.get("role", "")) for row in rows}
    if roles != {"development", "internal_test"} or len(rows) != 279:
        raise ValueError(f"Split manifest must contain only 279 development/internal-test cases; roles={roles}")
    if len(development) != 223 or len(internal) != 56:
        raise ValueError(
            f"Expected 223 development and 56 internal-test cases; got {len(development)} and {len(internal)}"
        )
    if {"pancreas_290", "pancreas_291"} & (set(development) | internal):
        raise ValueError("Excluded duplicate cases pancreas_290/pancreas_291 must not appear in the split")
    split_units: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        unit = str(row.get("split_unit_id", "")).strip()
        if not unit:
            raise ValueError(f"Missing split_unit_id for {row['case_id']}")
        split_units.setdefault(unit, []).append(row)
    for unit, members in split_units.items():
        if len({row.get("role", "") for row in members}) != 1 or len({row.get("cv_fold", "") for row in members}) != 1:
            raise ValueError(f"Dependent split unit crosses role or fold: {unit}")

    validation_counts: dict[str, int] = {}
    seen_validation: set[str] = set()
    for index, split in enumerate(splits):
        if not isinstance(split, dict):
            raise ValueError(f"Fold {index} must be an object with train and val lists")
        training = list(map(str, split.get("train", [])))
        validation = list(map(str, split.get("val", [])))
        if len(training) != len(set(training)) or len(validation) != len(set(validation)):
            raise ValueError(f"Fold {index} contains duplicate case IDs")
        expected_validation = {
            case_id for case_id, row in development.items() if str(row.get("cv_fold", "")) == str(index)
        }
        if set(validation) != expected_validation:
            raise ValueError(f"Fold {index} validation membership does not match the split manifest")
        if set(training) != set(development) - expected_validation:
            raise ValueError(f"Fold {index} training membership does not match the split manifest")
        if internal & (set(training) | set(validation)):
            raise ValueError(f"Fold {index} contains protected internal-test cases")
        if set(training) & set(validation):
            raise ValueError(f"Fold {index} training and validation sets overlap")
        validation_counts[str(index)] = len(validation)
        seen_validation.update(validation)
    if seen_validation != set(development):
        raise ValueError("Every development case must be validation in exactly one fold")
    if sorted(validation_counts.values()) != [74, 74, 75]:
        raise ValueError(f"Unexpected validation-fold counts: {validation_counts}")
    return validation_counts


@dataclass(frozen=True)
class ValidatedModelBundle:
    """Paths and immutable metadata for one checked nnU-Net run."""

    path: Path
    run_id: str
    training_git_commit: str
    training_environment: str
    evidence_status: str
    nnunet_version: str
    dataset_name: str
    configuration: str
    trainer: str
    plans_identifier: str
    checkpoint_name: str
    results_root: Path
    split_manifest_path: Path
    splits_path: Path
    dataset_json_path: Path
    plans_json_path: Path
    derived_dataset_provenance_path: Path
    derived_image_hashes_path: Path
    derived_label_hashes_path: Path
    manifest_sha256: str
    plans_sha256: str
    target_version: str
    target_mapping: dict[str, int]
    manifest_status: str
    fold_checkpoints: dict[str, Path]
    fold_checkpoint_hashes: dict[str, str]
    derived_image_hashes: dict[str, str]
    derived_label_hashes: dict[str, str]
    manifest_rows: tuple[dict[str, str], ...]
    validation_fold_counts: dict[str, int]
    raw: dict[str, Any]


@dataclass(frozen=True)
class OOFCase:
    case_id: str
    role: str
    fold: str
    split_unit_id: str
    manifest_status: str
    source_image_sha256: str
    derived_image_sha256: str


def load_and_validate_model_bundle(
    path: str | Path,
    *,
    split_manifest_override: str | Path | None = None,
) -> ValidatedModelBundle:
    """Load a portable bundle, verify hashes and enforce the CT protocol."""
    bundle_path = Path(path).expanduser().resolve()
    try:
        raw = json.loads(bundle_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read model bundle: {bundle_path}: {exc}") from exc
    if raw.get("schema_version") != 1:
        raise ValueError("Unsupported model bundle schema_version; expected 1")
    root = bundle_path.parent
    artifacts = raw.get("artifacts", {})
    if not isinstance(artifacts, dict):
        raise ValueError("Model bundle artifacts must be an object")

    manifest_item = artifacts.get("split_manifest")
    manifest_path = _verified_artifact(root, manifest_item, "split_manifest")
    if split_manifest_override is not None:
        override = Path(split_manifest_override).expanduser().resolve()
        if not override.is_file():
            raise ValueError(f"Split manifest override does not exist: {override}")
        if sha256_file(override) != str(manifest_item["sha256"]).lower():
            raise ValueError("Supplied split manifest does not match the model bundle hash")
        manifest_path = override

    splits_path = _verified_artifact(root, artifacts.get("splits_final"), "splits_final")
    dataset_json_path = _verified_artifact(root, artifacts.get("dataset_json"), "dataset_json")
    plans_json_path = _verified_artifact(root, artifacts.get("plans_json"), "plans_json")
    provenance_path = _verified_artifact(
        root, artifacts.get("derived_dataset_provenance"), "derived_dataset_provenance"
    )
    label_hashes_path = _verified_artifact(
        root, artifacts.get("derived_label_hashes"), "derived_label_hashes"
    )
    image_hashes_path = _verified_artifact(
        root, artifacts.get("derived_image_hashes"), "derived_image_hashes"
    )
    label_evidence = json.loads(label_hashes_path.read_text())
    if label_evidence.get("case_count") != 223 or label_evidence.get("labels") != [0, 1]:
        raise ValueError("Derived-label evidence must confirm 223 binary development labels")
    per_case_label_hashes = label_evidence.get("per_case_sha256", {})
    if (
        not isinstance(per_case_label_hashes, dict)
        or len(per_case_label_hashes) != 223
        or any(len(str(value)) != 64 for value in per_case_label_hashes.values())
    ):
        raise ValueError("Derived-label evidence must contain 223 per-case hashes")
    image_evidence = json.loads(image_hashes_path.read_text())
    per_case_image_hashes = image_evidence.get("per_case_sha256", {})
    if (
        image_evidence.get("case_count") != 223
        or not isinstance(per_case_image_hashes, dict)
        or len(per_case_image_hashes) != 223
        or any(len(str(value)) != 64 for value in per_case_image_hashes.values())
    ):
        raise ValueError("Derived-image evidence must contain 223 per-case hashes")

    target = raw.get("target", {})
    mapping = target.get("mapping") if isinstance(target, dict) else None
    if target.get("version") != TARGET_VERSION or mapping != TARGET_MAPPING:
        raise ValueError(
            f"Model bundle target must be {TARGET_VERSION} with mapping {TARGET_MAPPING}"
        )
    dataset_json = json.loads(dataset_json_path.read_text())
    labels = dataset_json.get("labels", {})
    if not isinstance(labels, dict) or set(labels.values()) != {0, 1}:
        raise ValueError("Derived nnU-Net dataset.json must define only binary labels 0 and 1")

    rows = _read_manifest(manifest_path)
    development_ids = {row["case_id"] for row in rows if row.get("role") == "development"}
    if set(per_case_label_hashes) != development_ids:
        raise ValueError("Derived-label hash evidence does not match development manifest membership")
    if set(per_case_image_hashes) != development_ids:
        raise ValueError("Derived-image hash evidence does not match development manifest membership")
    target_versions = {row.get("target_mapping_version", "") for row in rows}
    if target_versions != {TARGET_VERSION}:
        raise ValueError(f"Split manifest target mismatch: {sorted(target_versions)}")
    manifest_statuses = {row.get("manifest_status", "") for row in rows}
    if len(manifest_statuses) != 1:
        raise ValueError("Split manifest must have one consistent manifest_status")
    manifest_status = next(iter(manifest_statuses))
    validation_counts = _validate_splits(rows, splits_path)

    if not str(raw.get("results_root", "")).strip():
        raise ValueError("Model bundle is missing results_root")
    results_root = _relative_artifact(root, str(raw["results_root"]), "results_root")
    if not results_root.is_dir():
        raise ValueError(f"nnU-Net results root does not exist: {results_root}")
    required_text = {
        "run_id": str(raw.get("run_id", "")).strip(),
        "nnunet_version": str(raw.get("nnunet_version", "")).strip(),
        "dataset_name": str(raw.get("dataset_name", "")).strip(),
        "configuration": str(raw.get("configuration", "")).strip(),
        "trainer": str(raw.get("trainer", "")).strip(),
        "plans_identifier": str(raw.get("plans_identifier", "")).strip(),
        "checkpoint_name": str(raw.get("checkpoint_name", "")).strip(),
        "git_commit": str(raw.get("git_commit", "")).strip(),
        "environment": str(raw.get("environment", "")).strip(),
    }
    missing = [key for key, value in required_text.items() if not value]
    if missing:
        raise ValueError(f"Model bundle is missing required values: {', '.join(missing)}")
    training_folder = (
        results_root
        / required_text["dataset_name"]
        / f"{required_text['trainer']}__{required_text['plans_identifier']}__{required_text['configuration']}"
    )
    if dataset_json_path != (training_folder / "dataset.json").resolve():
        raise ValueError("dataset_json must be the copy inside the exact nnU-Net training-results folder")
    if plans_json_path != (training_folder / "plans.json").resolve():
        raise ValueError("plans_json must be the copy inside the exact nnU-Net training-results folder")

    folds = raw.get("folds", {})
    if (
        not isinstance(folds, dict)
        or not folds
        or not set(folds).issubset({"0", "1", "2"})
    ):
        raise ValueError(
            "Model bundle must declare at least one checkpoint "
            "using fold IDs 0, 1 or 2"
        )
    fold_paths: dict[str, Path] = {}
    fold_hashes: dict[str, str] = {}
    for fold in sorted(folds):
        checkpoint = _verified_artifact(root, folds[fold], f"folds.{fold}")
        expected_checkpoint = (training_folder / f"fold_{fold}" / required_text["checkpoint_name"]).resolve()
        if checkpoint != expected_checkpoint:
            raise ValueError(f"Fold {fold} checkpoint is not the file nnU-Net will load")
        fold_paths[fold] = checkpoint
        fold_hashes[fold] = str(folds[fold]["sha256"]).lower()

    if required_text["checkpoint_name"] != "checkpoint_final.pth":
        raise ValueError("Client demo requires checkpoint_final.pth")

    evidence_status = "FORMAL" if manifest_status in FORMAL_MANIFEST_STATUSES else "EXPLORATORY"
    return ValidatedModelBundle(
        path=bundle_path,
        run_id=required_text["run_id"],
        training_git_commit=required_text["git_commit"],
        training_environment=required_text["environment"],
        evidence_status=evidence_status,
        nnunet_version=required_text["nnunet_version"],
        dataset_name=required_text["dataset_name"],
        configuration=required_text["configuration"],
        trainer=required_text["trainer"],
        plans_identifier=required_text["plans_identifier"],
        checkpoint_name=required_text["checkpoint_name"],
        results_root=results_root,
        split_manifest_path=manifest_path,
        splits_path=splits_path,
        dataset_json_path=dataset_json_path,
        plans_json_path=plans_json_path,
        derived_dataset_provenance_path=provenance_path,
        derived_image_hashes_path=image_hashes_path,
        derived_label_hashes_path=label_hashes_path,
        manifest_sha256=str(manifest_item["sha256"]).lower(),
        plans_sha256=str(artifacts["plans_json"]["sha256"]).lower(),
        target_version=TARGET_VERSION,
        target_mapping=dict(TARGET_MAPPING),
        manifest_status=manifest_status,
        fold_checkpoints=fold_paths,
        fold_checkpoint_hashes=fold_hashes,
        derived_image_hashes={str(key): str(value) for key, value in per_case_image_hashes.items()},
        derived_label_hashes={str(key): str(value) for key, value in per_case_label_hashes.items()},
        manifest_rows=tuple(rows),
        validation_fold_counts=validation_counts,
        raw=raw,
    )


def resolve_oof_case(bundle: ValidatedModelBundle, case_id: str, requested_fold: str = "auto") -> OOFCase:
    """Resolve one development case and reject protected or wrong-fold use."""
    matches = [row for row in bundle.manifest_rows if row["case_id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"Case ID must occur exactly once in the split manifest: {case_id}")
    row = matches[0]
    role = str(row.get("role", ""))
    if role != "development":
        raise ValueError(f"OOF inference requires role=development; {case_id} has role={role}")
    fold = str(row.get("cv_fold", ""))
    if fold not in bundle.fold_checkpoints:
        raise ValueError(f"Development case has invalid or unavailable cv_fold: {case_id}: {fold}")
    if requested_fold != "auto" and str(requested_fold) != fold:
        raise ValueError(f"Wrong OOF fold for {case_id}: requested {requested_fold}, expected {fold}")
    source_image_sha256 = str(row.get("image_sha256", "")).lower()
    if len(source_image_sha256) != 64:
        raise ValueError(f"Split manifest is missing image_sha256 for {case_id}")
    return OOFCase(
        case_id=case_id,
        role=role,
        fold=fold,
        split_unit_id=str(row.get("split_unit_id", "")),
        manifest_status=bundle.manifest_status,
        source_image_sha256=source_image_sha256,
        derived_image_sha256=bundle.derived_image_hashes[case_id],
    )
