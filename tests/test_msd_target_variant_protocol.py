"""Regression tests for immutable, target-specific frozen CT protocol variants."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import zipfile

from scripts.create_msd_target_variant_protocol import DEFAULT_TARGET_VERSION, create_variant
from scripts.package_msd_frozen_development_upload import build_archive


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _source(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    root.mkdir()
    rows = []
    for index in range(279):
        role = "development" if index < 223 else "internal_test"
        rows.append({"case_id": f"pancreas_{index:03d}", "role": role, "cv_fold": str(index % 3) if role == "development" else "", "target_mapping_version": "old", "manifest_version": "old"})
    _write_csv(root / "manifest.csv", list(rows[0]), rows)
    eligibility = [{"case_id": row["case_id"], "target_mapping_version": "old"} for row in rows]
    _write_csv(root / "primary_eligibility_manifest.csv", list(eligibility[0]), eligibility)
    (root / "provenance.json").write_text(json.dumps({"freeze_status": "FROZEN"}))
    (root / "subgroup_support.csv").write_text("stratum,overall\na,279\n")
    (root / "README.md").write_text("source")
    (root / "SHA256SUMS").write_text("source")
    return root


def test_variant_changes_only_target_metadata_and_preserves_membership(tmp_path: Path) -> None:
    source = _source(tmp_path)
    output = tmp_path / "variant"
    create_variant(source, output)

    with (output / "manifest.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 279
    assert sum(row["role"] == "development" for row in rows) == 223
    assert sum(row["role"] == "internal_test" for row in rows) == 56
    assert {row["target_mapping_version"] for row in rows} == {DEFAULT_TARGET_VERSION}
    assert {row["manifest_version"] for row in rows} == {"msd_task07_ct_tumour_merged_split_frozen_v1"}

    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["target_mapping"] == {"0": 0, "1": 1, "2": 1}
    assert provenance["membership_changed_from_source"] is False
    assert "2` | `1`" in (output / "README.md").read_text()


def test_multiclass_variant_preserves_the_original_three_source_labels(tmp_path: Path) -> None:
    source = _source(tmp_path)
    output = tmp_path / "multiclass"
    create_variant(
        source, output,
        target_version="msd_task07_multiclass_ct_v1",
        target_mapping={"0": 0, "1": 1, "2": 2},
        manifest_version="msd_task07_ct_multiclass_split_frozen_v1",
        title="MSD Task07 CT original-label frozen protocol v1",
        target_meaning="Original three-class MSD representation: background, pancreas, and tumour/mass remain distinct classes.",
        comparison_role="SECONDARY_SOURCE_LABEL_COMPARATOR; does not replace either binary target.",
    )
    with (output / "manifest.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {row["target_mapping_version"] for row in rows} == {"msd_task07_multiclass_ct_v1"}
    assert {row["manifest_version"] for row in rows} == {"msd_task07_ct_multiclass_split_frozen_v1"}
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["target_mapping"] == {"0": 0, "1": 1, "2": 2}
    assert provenance["roles_or_folds_changed_from_source"] is False


def test_development_upload_excludes_locked_and_macos_metadata(tmp_path: Path) -> None:
    source = _source(tmp_path)
    variant = tmp_path / "variant"
    create_variant(source, variant)
    raw = tmp_path / "raw"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir()
    manifest = variant / "manifest.csv"
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        case_id = row["case_id"]
        image, label = raw / "imagesTr" / f"{case_id}.nii.gz", raw / "labelsTr" / f"{case_id}.nii.gz"
        image.write_bytes(f"image-{case_id}".encode())
        label.write_bytes(f"label-{case_id}".encode())
        row["image_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
        row["mask_sha256"] = hashlib.sha256(label.read_bytes()).hexdigest()
    _write_csv(manifest, list(rows[0]), rows)

    archive = tmp_path / "development.zip"
    build_archive(raw, manifest, archive, "unique-development-root")
    with zipfile.ZipFile(archive) as contents:
        names = contents.namelist()
    assert len([name for name in names if name.endswith(".nii.gz")]) == 446
    assert not any("pancreas_223" in name or "__MACOSX" in name or ".DS_Store" in name for name in names)
    assert all(name.startswith("unique-development-root/") for name in names)
