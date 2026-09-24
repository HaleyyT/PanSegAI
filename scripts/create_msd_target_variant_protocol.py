#!/usr/bin/env python3
"""Create a target-specific copy of the frozen MSD Task07 CT protocol.

This utility changes only the *derived-label contract* carried by protocol
metadata.  It never reads, rewrites, or copies raw NIfTI images or masks.
Membership, role assignment, folds, hashes, and the duplicate policy are
inherited byte-for-byte in meaning from the supplied frozen source package.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


DEFAULT_TARGET_VERSION = "pansegai_pancreas_tumour_union_ct_v1"
DEFAULT_TARGET_MAPPING = {"0": 0, "1": 1, "2": 1}
DEFAULT_MANIFEST_VERSION = "msd_task07_ct_tumour_merged_split_frozen_v1"
DEFAULT_TITLE = "MSD Task07 CT tumour-merged frozen protocol v1"
DEFAULT_TARGET_MEANING = "Binary whole pancreatic foreground: MSD label 1 pancreas and label 2 tumour/mass are both foreground."
DEFAULT_COMPARISON_ROLE = "SECONDARY_TARGET_COMPARATOR; does not replace pansegai_pancreas_parenchyma_ct_v1."

REQUIRED_FILES = (
    "manifest.csv",
    "primary_eligibility_manifest.csv",
    "provenance.json",
    "subgroup_support.csv",
    "README.md",
    "SHA256SUMS",
)


def sha256(path: Path) -> str:
    """Return a content hash without loading a whole artifact into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _validate_source(source: Path) -> None:
    missing = [name for name in REQUIRED_FILES if not (source / name).is_file()]
    if missing:
        raise ValueError(f"Frozen source package is incomplete: {', '.join(missing)}")
    provenance = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    if provenance.get("freeze_status") != "FROZEN":
        raise ValueError("Source package is not marked FROZEN.")
    _, manifest = _read_csv(source / "manifest.csv")
    roles = {"development": 0, "internal_test": 0}
    for row in manifest:
        if row.get("role") in roles:
            roles[row["role"]] += 1
    if len(manifest) != 279 or roles != {"development": 223, "internal_test": 56}:
        raise ValueError("Source package does not contain the expected frozen 223/56 split.")


def create_variant(
    source: Path,
    output: Path,
    *,
    target_version: str = DEFAULT_TARGET_VERSION,
    target_mapping: dict[str, int] = DEFAULT_TARGET_MAPPING,
    manifest_version: str = DEFAULT_MANIFEST_VERSION,
    title: str = DEFAULT_TITLE,
    target_meaning: str = DEFAULT_TARGET_MEANING,
    comparison_role: str = DEFAULT_COMPARISON_ROLE,
) -> None:
    """Create the immutable metadata-only target variant at ``output``."""
    source, output = source.resolve(), output.resolve()
    _validate_source(source)
    if not target_version or set(target_mapping) != {"0", "1", "2"} or any(value not in {0, 1, 2} for value in target_mapping.values()):
        raise ValueError("Target mapping must define integer outputs for every MSD source label 0, 1, and 2.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing protocol directory: {output}")
    output.mkdir(parents=True)

    # The subgroup accounting is based on membership and audit covariates, so
    # it is intentionally retained unchanged for this target-only variant.
    shutil.copy2(source / "subgroup_support.csv", output / "subgroup_support.csv")

    for filename in ("manifest.csv", "primary_eligibility_manifest.csv"):
        fields, rows = _read_csv(source / filename)
        for row in rows:
            row["target_mapping_version"] = target_version
            if filename == "manifest.csv":
                row["manifest_version"] = manifest_version
        _write_csv(output / filename, fields, rows)

    source_provenance = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    provenance = {
        "freeze_status": "FROZEN",
        "protocol_type": "TARGET_SPECIFIC_FROZEN_VARIANT",
        "frozen_manifest_version": manifest_version,
        "target_mapping_version": target_version,
        "target_mapping": target_mapping,
        "target_meaning": target_meaning,
        "comparison_role": comparison_role,
        "source_frozen_protocol": str(source),
        "source_frozen_manifest_sha256": sha256(source / "manifest.csv"),
        "target_variant_manifest_sha256": sha256(output / "manifest.csv"),
        "membership_changed_from_source": False,
        "roles_or_folds_changed_from_source": False,
        "source_freeze_status": source_provenance["freeze_status"],
        "raw_data_policy": "No raw NIfTI image or mask was changed. Mapping is applied only when creating a versioned derived dataset or evaluating it.",
        "duplicate_policy": "Inherited unchanged: pancreas_290 and pancreas_291 remain excluded from the primary cohort.",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    mapping_rows = "".join(
        f"| `{source_label}` | `{derived_label}` | {'background' if source_label == '0' else ('pancreas' if source_label == '1' else 'tumour/mass')} |\n"
        for source_label, derived_label in target_mapping.items()
    )
    (output / "README.md").write_text(
        f"# {title}\n\n"
        "**Status:** `FROZEN` — target-specific protocol variant\n\n"
        "This package preserves the frozen 279-case cohort, 223 development / 56 locked internal-test roles, "
        "three development folds, hashes, and duplicate policy from the source frozen protocol. The only changed "
        "contract is the target mapping:\n\n"
        "| Source label | Derived target | Meaning |\n"
        "| --- | --- | --- |\n"
        f"{mapping_rows}\n"
        f"Target version: `{target_version}`. {target_meaning} This protocol is a separate comparator and does not "
        "overwrite the parenchyma-only or tumour-merged target definitions. Raw masks remain immutable.\n\n"
        "Use only development cases for fingerprinting, planning, preprocessing, training, checkpoint selection, "
        "and failure analysis. Do not open the 56 locked internal-test cases until final evaluation is authorised.\n",
        encoding="utf-8",
    )

    hashes = [f"{sha256(output / name)}  {name}" for name in ("manifest.csv", "primary_eligibility_manifest.csv", "provenance.json", "subgroup_support.csv", "README.md")]
    (output / "SHA256SUMS").write_text("\n".join(hashes) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Existing frozen MSD CT protocol directory.")
    parser.add_argument("--output", type=Path, required=True, help="New target-specific protocol directory; must not exist.")
    parser.add_argument("--target-version", default=DEFAULT_TARGET_VERSION)
    parser.add_argument("--target-mapping-json", default=json.dumps(DEFAULT_TARGET_MAPPING), help='JSON mapping, e.g. {"0": 0, "1": 1, "2": 2}.')
    parser.add_argument("--manifest-version", default=DEFAULT_MANIFEST_VERSION)
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--target-meaning", default=DEFAULT_TARGET_MEANING)
    parser.add_argument("--comparison-role", default=DEFAULT_COMPARISON_ROLE)
    args = parser.parse_args()
    try:
        mapping = json.loads(args.target_mapping_json)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--target-mapping-json must be valid JSON: {exc}") from exc
    create_variant(
        args.source, args.output, target_version=args.target_version, target_mapping=mapping,
        manifest_version=args.manifest_version, title=args.title, target_meaning=args.target_meaning,
        comparison_role=args.comparison_role,
    )
    print(f"Created target-specific frozen protocol: {args.output}")


if __name__ == "__main__":
    main()
