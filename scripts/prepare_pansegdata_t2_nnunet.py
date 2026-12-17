#!/usr/bin/env python3
"""Prepare a safe PanSegData T2 MRI nnU-Net derivative or a smoke dataset.

This launcher intentionally does not execute nnU-Net fingerprinting, planning,
or preprocessing.  Those commands are separate formal stages and can run only
after this launcher has produced a formal development-only derivative from a
READY gate and FROZEN manifest.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from pansegai.data.mri_nnunet_preprocessing import (
    FORMAL_MODE,
    SMOKE_MODE,
    MRIReadinessError,
    build_nnunet_derivative,
    build_readiness_record,
    discover_smoke_manifest,
    load_frozen_manifest,
    load_geometry_policy,
    load_target_mapping,
    read_json,
    validate_readiness,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_SUMMARY = PROJECT_ROOT / "reports/data_audit/pansegdata_t2/dataset_summary_v1.json"
DEFAULT_SPLIT_GATE = PROJECT_ROOT / "reports/data_audit/pansegdata_t2/split_gate_v1.json"
DEFAULT_READINESS = PROJECT_ROOT / "reports/preprocessing/pansegdata_t2/preprocessing_readiness_v2.json"
DEFAULT_TARGET = PROJECT_ROOT / "configs/labels/pansegai_mri_pancreas_organ_t2_candidate_v1.json"
DEFAULT_GEOMETRY_POLICY = PROJECT_ROOT / "configs/geometry/pansegdata_t2_geometry_policy_v1.json"


def write_readiness(args: argparse.Namespace) -> int:
    """Write the honest current gate from immutable audit summaries."""
    readiness = build_readiness_record(read_json(args.audit_summary), read_json(args.split_gate))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(readiness, indent=2) + "\n", encoding="utf-8")
    owners = {
        "TARGET_SEMANTICS_FROZEN": "MRI methodology reviewer", "PATIENT_OR_GROUP_ID_VERIFIED": "MRI data-governance owner",
        "CENTRE_IDENTITY_RECONCILED": "MRI data-governance owner", "METADATA_GAPS_RECONCILED_OR_DOCUMENTED": "MRI data-governance owner",
        "DUPLICATE_POLICY_FROZEN": "MRI methodology reviewer", "IMAGE_MASK_GEOMETRY_APPROVED": "MRI QC reviewer",
        "HUMAN_QC_COMPLETE": "MRI QC reviewer", "INDEPENDENT_AUDIT_REVIEW_PASS": "Independent MRI reviewer",
        "DATASET_ROLES_FROZEN": "Split-methodology reviewer", "PATIENT_GROUP_SPLIT_FROZEN": "Split-methodology reviewer",
        "DEVELOPMENT_FOLDS_FROZEN": "Split-methodology reviewer", "LICENSE_USAGE_STATUS_DOCUMENTED": "Dataset licence owner",
    }
    report = f"""# PanSegData T2 MRI nnU-Net preprocessing readiness v2

**Verdict:** `{readiness['status']}` for formal MRI nnU-Net derived-data preparation.

## What this check consumed

- Audit version: `{readiness['audit_version']}`
- Candidate target version: `{readiness['target_version']}`
- Split-manifest version: `{readiness['split_manifest_version']}`
- Raw MRI and masks modified: `NO`

## Current formal decision

Formal dataset generation, nnU-Net fingerprinting, planning and preprocessing
must not run. The source audit still has unresolved scientific and provenance
gates, so no formal development membership or patient/group split exists. A
four-case technical smoke derivative is permitted only when explicitly labelled
`MRI_MVP_EXPLORATORY`, `DEVELOPMENT_ONLY`, and `NOT_FORMAL_EVIDENCE`.

## Gate evidence and current decision

| Gate | Status | Evidence | Owner | Required action |
| --- | --- | --- | --- | --- |
""" + "\n".join(f"| `{gate}` | `{entry['status']}` | `{entry['evidence_path']}` ({entry['evidence_version']}) | {owners[gate]} | Record `{entry['required']}` evidence; observed `{entry['observed']}` |" for gate, entry in readiness["gate_statuses"].items()) + """

## Required next actions

1. Freeze source-supported MRI pancreas-target semantics.
2. Verify patient/dependency and centre identities, then reconcile remaining metadata gaps.
3. Freeze a reviewed duplicate/dependency policy and close geometry investigations.
4. Complete human QC, second review/reconciliation and independent audit review.
5. Document licence/usage status, then create the patient/group-level frozen development split and folds.

## Evidence boundary

No formal derived dataset, fingerprint, plan, normalization, target spacing or
training result has been created by this blocked-state check. This is intentional:
those artifacts must be learned only from the later frozen development cohort.
"""
    (args.output.parent / "preprocessing_report_v2.md").write_text(report, encoding="utf-8")
    print(f"MRI preprocessing readiness: {readiness['status']}")
    if readiness["blocking_gates"]:
        print("Blocking gates:")
        for gate in readiness["blocking_gates"]:
            print(f"- {gate}")
    return 0


def build(args: argparse.Namespace) -> int:
    """Build either a gated formal derivative or an explicitly named smoke set."""
    # Smoke mode has no formal authority and therefore must not require a
    # formal readiness file that is correctly absent while approvals are open.
    readiness = read_json(args.readiness) if args.mode == FORMAL_MODE and args.readiness else {}
    if args.mode == FORMAL_MODE:
        # Readiness is checked first so the user sees the real scientific gate,
        # rather than a downstream target-config error masking it.
        validate_readiness(readiness, FORMAL_MODE)
    target = load_target_mapping(args.target_config, args.mode)
    if args.mode == FORMAL_MODE:
        if args.manifest is None:
            raise MRIReadinessError("FORMAL mode requires --manifest with frozen development membership.")
        geometry_policy = load_geometry_policy(args.geometry_policy, FORMAL_MODE)
        rows = load_frozen_manifest(args.manifest, target["target_version"], geometry_policy["geometry_policy_version"])
    else:
        if args.images_dir is None or args.labels_dir is None or not args.case_ids:
            raise MRIReadinessError("SMOKE mode requires --images-dir, --labels-dir and one to four --case-id values.")
        audit_rows = None
        if args.smoke_audit_case_csv:
            with args.smoke_audit_case_csv.open(newline="", encoding="utf-8") as handle:
                audit_rows = list(csv.DictReader(handle))
        rows = discover_smoke_manifest(args.images_dir, args.labels_dir, args.case_ids, target["target_version"], audit_rows)
        geometry_policy = None
    verification = build_nnunet_derivative(
        rows=rows,
        target_config=target,
        output_root=args.output_root,
        dataset_id=args.dataset_id,
        mode=args.mode,
        project_root=PROJECT_ROOT,
        manifest_path=args.manifest,
        geometry_policy=geometry_policy,
    )
    print(json.dumps(verification, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    readiness = commands.add_parser("readiness", help="Write the current formal-readiness gate.")
    readiness.add_argument("--audit-summary", type=Path, default=DEFAULT_AUDIT_SUMMARY)
    readiness.add_argument("--split-gate", type=Path, default=DEFAULT_SPLIT_GATE)
    readiness.add_argument("--output", type=Path, default=DEFAULT_READINESS)
    readiness.set_defaults(handler=write_readiness)

    build_parser = commands.add_parser("build", help="Build a formal or smoke nnU-Net raw derivative.")
    build_parser.add_argument("--mode", choices=(FORMAL_MODE, SMOKE_MODE), required=True)
    build_parser.add_argument("--target-config", type=Path, default=DEFAULT_TARGET)
    build_parser.add_argument("--readiness", type=Path, default=DEFAULT_READINESS)
    build_parser.add_argument("--manifest", type=Path, help="Required FROZEN development manifest for FORMAL mode.")
    build_parser.add_argument("--geometry-policy", type=Path, default=DEFAULT_GEOMETRY_POLICY, help="FROZEN geometry policy required for FORMAL mode.")
    build_parser.add_argument("--images-dir", type=Path, help="Source imagesTr directory for SMOKE mode.")
    build_parser.add_argument("--labels-dir", type=Path, help="Source labelsTr directory for SMOKE mode.")
    build_parser.add_argument("--smoke-audit-case-csv", type=Path, help="Optional audit rows; when supplied, every SMOKE case must be eligible, resolved, nonduplicate and development-only.")
    build_parser.add_argument("--case-id", dest="case_ids", action="append", default=[], help="One explicitly selected SMOKE case; repeat up to four times.")
    build_parser.add_argument("--dataset-id", type=int, required=True, help="Unused nnU-Net dataset ID, 1--999.")
    build_parser.add_argument("--output-root", type=Path, required=True, help="New directory outside raw source data.")
    build_parser.set_defaults(handler=build)

    args = parser.parse_args()
    try:
        return args.handler(args)
    except MRIReadinessError as exc:
        parser.exit(2, f"STOP — {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
