#!/usr/bin/env python3
"""Validate a supplied AMOS evidence package without opening CT or model outputs.

This verifies delivered artifacts, not the remote raw-volume measurements or
clinical contour suitability. Results are written separately; sealed inputs stay intact.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def indexed(items):
    result = {r["case_id"]: r for r in items}
    if len(result) != len(items):
        raise ValueError("Duplicate case IDs")
    return result


def validate(package):
    seals = json.loads((package / "SHA256SUMS.json").read_text())
    for relative, expected in seals.items():
        path = (package / relative).resolve()
        if not path.is_relative_to(package.resolve()) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing, unsafe or changed sealed evidence: {relative}")
    manifest = indexed(rows(package / "evidence/cohort_decisions_v1/pending_cohort_manifest_v3.csv"))
    checks = indexed(rows(package / "all_reference_checks.csv"))
    worksheet = indexed(rows(package / "qualified_review_worksheet.csv"))
    pairs = rows(package / "patient_linkage_review.csv")
    if len(manifest) != 500 or len(checks) != 300 or set(checks) != set(worksheet):
        raise ValueError("Expected 500 candidate IDs and matching 300-row check/worksheet sets")
    public = {k for k, r in manifest.items() if r["reference_sha256"]}
    if public != set(checks):
        raise ValueError("Public paired cases do not match all-reference checks")
    roles = Counter(r["protected_eligibility"] for r in manifest.values())
    expected = {"excluded_missing_public_reference": 200, "excluded_technical_check": 3,
                "quarantined_patient_linkage": 34, "quarantined_uncertain_coverage": 1,
                "candidate_after_conservative_handling_semantics_pending": 262}
    if dict(roles) != expected:
        raise ValueError(f"Cohort accounting differs: {dict(roles)}")
    retained = {k for k, r in manifest.items() if r["protected_eligibility"] == "candidate_after_conservative_handling_semantics_pending"}
    linked = [r[field] for r in pairs for field in ("case_a", "case_b")]
    quarantine = {k for k, r in manifest.items() if r["protected_eligibility"] == "quarantined_patient_linkage"}
    if len(pairs) != 17 or len(set(linked)) != 34 or set(linked) != quarantine:
        raise ValueError("Linkage pair ledger does not account for exactly 34 quarantined scans")
    if {k for k, r in manifest.items() if r["protected_eligibility"] == "excluded_technical_check"} != {"amos_0225", "amos_0249", "amos_0358"}:
        raise ValueError("Technical case exclusions changed")
    if any(r["cohort_status"] != "DRAFT_NOT_FROZEN" or r["final_inference_authorised"] != "false" for r in manifest.values()):
        raise ValueError("Draft package claims an unexpected freeze/authorisation")
    for case, check in checks.items():
        original = manifest[case]; w = worksheet[case]
        if any(check[field] != original[field] for field in ("image_sha256", "reference_sha256")):
            raise ValueError(f"Evidence identities disagree: {case}")
        if w["reference_sha256"] != check["reference_sha256"] or w["current_handling"] != original["protected_eligibility"]:
            raise ValueError(f"Worksheet identity/handling mismatch: {case}")
        if (w["in_conservative_retained_pool"] == "true") != (case in retained):
            raise ValueError(f"Worksheet membership mismatch: {case}")
        for field in ("pancreas_voxels", "component_count_26"):
            if int(check[field]) < 1:
                raise ValueError(f"Invalid nonempty-reference record: {case}")
        components = json.loads(check["component_sizes_voxels"])
        if len(components) != int(check["component_count_26"]) or sum(components) != int(check["pancreas_voxels"]):
            raise ValueError(f"Component accounting mismatch: {case}")
        if abs(max(components) / sum(components) - float(check["largest_component_fraction"])) > 1e-10:
            raise ValueError(f"Main-component fraction mismatch: {case}")
        if check["file_identity_status"] != "PASS" or check["geometry_correspondence"] != "PASS" or not set(json.loads(check["label_inventory"])).issubset(range(16)):
            raise ValueError(f"Technical evidence not PASS: {case}")
        if w["qualified_reviewer"] or w["review_date"]:
            raise ValueError("Unexpected signed clinical fields: must inspect supplied human evidence")
    boundary = [k for k, r in checks.items() if r["boundary_faces"]]
    if boundary != ["amos_0404"] or manifest[boundary[0]]["protected_eligibility"] != "quarantined_uncertain_coverage":
        raise ValueError("Coverage quarantine inconsistent")
    coverage = json.loads((package / "selection_coverage_analysis.json").read_text())
    for name, ids in (("public_pairs", public), ("conservative_candidates", retained)):
        for field, source in (("site_codes", "site_code"), ("scanners", "scanner"), ("source_split", "original_split")):
            if dict(Counter(manifest[k][source] for k in ids)) != coverage[name][field]:
                raise ValueError(f"Selection strata mismatch: {name}/{field}")
    findings = {"status": "DELIVERED_EVIDENCE_VALIDATION_COMPLETE", "sealed_files_verified": len(seals),
        "package_seal_sha256": digest(package / "SHA256SUMS.json"), "source_rows": 500,
        "public_pairs": 300, "provisional_retained_scans": 262, "cohort_accounting": dict(roles),
        "linkage_pairs": 17, "retained_multiple_components": sum(int(checks[k]["component_count_26"]) > 1 for k in retained),
        "retained_axis2_gap_flags": sum(int(checks[k]["empty_native_axis2_slices"]) > 0 for k in retained),
        "boundary_cases": boundary, "remote_raw_volume_checks_rerun": False,
        "raw_source_paths_accessible_locally": sum(Path(manifest[k]["image_path"]).is_file() and Path(manifest[k]["reference_path"]).is_file() for k in public),
        "clinical_approval": False, "human_signoff": False, "cohort_frozen": False, "inference_authorised": False}
    return findings, manifest, checks, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.package.resolve()):
        raise ValueError("Outputs must be outside the sealed source package")
    findings, manifest, checks, pairs = validate(args.package)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "validation_results.json").write_text(json.dumps(findings, indent=2) + "\n")
    ledger = []
    for case, check in checks.items():
        r = manifest[case]
        ledger.append({"case_id": case, "current_handling_unchanged": r["protected_eligibility"],
            "technical_evidence_consistency": "PASS", "bounded_review_status": "COMPLETE",
            "reviewer": "Codex AI-assisted evidence screening; no human or clinical signoff",
            "review_date": "2026-10-06", "reference_sha256": check["reference_sha256"],
            "component_count_26": check["component_count_26"], "axis2_gap_count": check["empty_native_axis2_slices"],
            "semantic_conclusion": "INSUFFICIENT_EVIDENCE_FOR_MSD_UNION_EQUIVALENCE",
            "full_volume_visual_review_performed": False, "reference_modified": False,
            "recommended_handling": "RETAIN_PROVISIONAL_WITH_FLAGS" if case in {k for k,v in manifest.items() if v["protected_eligibility"] == "candidate_after_conservative_handling_semantics_pending"} else "PRESERVE_EXISTING_EXCLUSION_OR_QUARANTINE"})
    with (args.output / "case_screening_response.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ledger[0])); writer.writeheader(); writer.writerows(ledger)
    (args.output / "linkage_response.json").write_text(json.dumps([
        {"case_a": r["case_a"], "case_b": r["case_b"], "screening_review": "COMPLETE",
         "identity_conclusion": "UNRESOLVED_NOT_CONFIRMED_DUPLICATES", "recommendation": "KEEP_BOTH_QUARANTINED_PENDING_CURATOR_EVIDENCE"}
        for r in pairs], indent=2) + "\n")
    print(json.dumps(findings, indent=2))


if __name__ == "__main__": main()
