"""Evidence-gated, output-only PanSegData T2 MRI preparation for nnU-Net.

Formal generation is intentionally blocked until a reviewed target, geometry
policy and full DEV/LOCKED manifest exist.  A four-case audit-safe smoke path
only verifies technical layout/Kaggle setup; it is never formal evidence.
"""
from __future__ import annotations

import csv, datetime as dt, json, re, shutil, subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping
import nibabel as nib
import numpy as np
from pansegai.data.mri_audit import content_digest, geometry_comparison, geometry_issues, released_case_id, sha256_stream, validate_labels

PREPROCESSING_VERSION = "pansegdata_t2_nnunet_derived_v2"
FORMAL_MODE, SMOKE_MODE = "FORMAL", "SMOKE"
FORMAL_READINESS_STATUS, FORMAL_MANIFEST_STATUS, FORMAL_TARGET_STATUS = "READY", "FROZEN", "FROZEN"
SMOKE_EVIDENCE_LABELS = ("MRI_MVP_EXPLORATORY", "DEVELOPMENT_ONLY", "NOT_FORMAL_EVIDENCE")
REQUIRED_FORMAL_GATES = ("TARGET_SEMANTICS_FROZEN", "PATIENT_OR_GROUP_ID_VERIFIED", "CENTRE_IDENTITY_RECONCILED", "METADATA_GAPS_RECONCILED_OR_DOCUMENTED", "DUPLICATE_POLICY_FROZEN", "IMAGE_MASK_GEOMETRY_APPROVED", "HUMAN_QC_COMPLETE", "INDEPENDENT_AUDIT_REVIEW_PASS", "DATASET_ROLES_FROZEN", "PATIENT_GROUP_SPLIT_FROZEN", "DEVELOPMENT_FOLDS_FROZEN", "LICENSE_USAGE_STATUS_DOCUMENTED")
ALLOWED_FORMAL_DISPOSITIONS = {"ELIGIBLE", "ELIGIBLE_WITH_FLAG"}
CASE_ID_PATTERN, SHA256_PATTERN = re.compile(r"^[A-Za-z0-9_]+$"), re.compile(r"^[0-9a-f]{64}$")
FULL_MANIFEST_FIELDS = ("derived_case_id", "source_case_id", "patient_id", "dependency_group_id", "duplicate_group_id", "split_unit_id", "dataset_role", "cv_fold", "source_image_path", "source_mask_path", "source_image_sha256", "source_mask_sha256", "technical_disposition", "review_status", "manifest_status", "target_version", "split_manifest_version", "duplicate_policy_version", "geometry_policy_version", "source_dataset_version", "code_version", "provenance_evidence_path", "geometry_review_status", "geometry_review_evidence")

class MRIReadinessError(RuntimeError):
    """Raised when source evidence is not safe for the requested operation."""

def sha256_path(path: Path) -> str:
    with path.open("rb") as handle: return sha256_stream(handle)

def git_revision(project_root: Path | None) -> str:
    if project_root is None: return "UNKNOWN"
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    except FileNotFoundError:
        # A distributed ZIP need not include Git. Never invent a commit identity.
        return "UNKNOWN"
    return result.stdout.strip() if result.returncode == 0 else "UNKNOWN"

def is_within(path: Path, parent: Path) -> bool:
    try: path.resolve().relative_to(parent.resolve())
    except ValueError: return False
    return True

def require_safe_output_root(output_root: Path, source_paths: Iterable[Path], project_root: Path | None) -> None:
    """Refuse overwrite/collision with sources or immutable ``data/raw``."""
    output = output_root.resolve()
    if output.exists(): raise MRIReadinessError(f"Derived output already exists; refuse overwrite: {output}")
    for source in source_paths:
        source = source.resolve()
        if is_within(output, source) or is_within(source, output): raise MRIReadinessError(f"Derived output collides with source path: {output} <-> {source}")
    if project_root and is_within(output, project_root / "data" / "raw"): raise MRIReadinessError("Derived output must not be created under immutable data/raw.")

def read_json(path: Path) -> dict[str, Any]:
    try: value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc: raise MRIReadinessError(f"Missing JSON artifact: {path}") from exc
    if not isinstance(value, dict): raise MRIReadinessError(f"Expected a JSON object: {path}")
    return value

def _gate(passed: bool, path: str, version: str, observed: str, required: str) -> dict[str, str]:
    return {"status": "PASS" if passed else "BLOCKED", "evidence_path": path, "evidence_version": version, "observed": observed, "required": required}

def build_readiness_record(audit: Mapping[str, Any], split_gate: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed using explicit positive evidence—not absence of blocker text."""
    av, sv = str(audit.get("audit_version", "UNKNOWN")), str(split_gate.get("manifest_version", "UNKNOWN"))
    path, splitpath = "reports/data_audit/pansegdata_t2/dataset_summary_v1.json", "reports/data_audit/pansegdata_t2/split_gate_v1.json"
    def audit_gate(name: str, section: str, accepted: set[str]) -> dict[str, str]:
        status = str(audit.get(section, {}).get("status", "UNKNOWN")); return _gate(status in accepted, path, av, status, " or ".join(sorted(accepted)))
    def split(name: str, section: str) -> dict[str, str]:
        status = str(split_gate.get(section, {}).get("status", "UNKNOWN")); return _gate(status == "FROZEN", splitpath, sv, status, "FROZEN")
    target = audit.get("target", {}); patient = audit.get("patient_grouping", {}); human = audit.get("human_qc", {}); licensing = audit.get("licensing", {})
    gates = {
      "TARGET_SEMANTICS_FROZEN": _gate(str(target.get("status")) == "FROZEN", path, av, str(target.get("status", "UNKNOWN")), "FROZEN"),
      "PATIENT_OR_GROUP_ID_VERIFIED": _gate(str(patient.get("status")) == "VERIFIED", path, av, str(patient.get("status", "UNKNOWN")), "VERIFIED"),
      "CENTRE_IDENTITY_RECONCILED": audit_gate("", "centre_reconciliation", {"APPROVED"}),
      "METADATA_GAPS_RECONCILED_OR_DOCUMENTED": audit_gate("", "metadata_reconciliation", {"COMPLETE"}),
      "DUPLICATE_POLICY_FROZEN": audit_gate("", "duplicate_policy", {"FROZEN"}),
      "IMAGE_MASK_GEOMETRY_APPROVED": audit_gate("", "geometry_review", {"APPROVED"}),
      "HUMAN_QC_COMPLETE": _gate(str(human.get("status")) == "COMPLETE", path, av, str(human.get("status", "UNKNOWN")), "COMPLETE"),
      "INDEPENDENT_AUDIT_REVIEW_PASS": audit_gate("", "independent_audit_review", {"PASS"}),
      "DATASET_ROLES_FROZEN": split("", "dataset_roles"), "PATIENT_GROUP_SPLIT_FROZEN": split("", "patient_group_split"), "DEVELOPMENT_FOLDS_FROZEN": split("", "development_folds"),
      "LICENSE_USAGE_STATUS_DOCUMENTED": _gate(str(licensing.get("status")) in {"CONSISTENT", "DOCUMENTED"}, path, av, str(licensing.get("status", "UNKNOWN")), "CONSISTENT or DOCUMENTED"),
    }
    blocking = [key for key in REQUIRED_FORMAL_GATES if gates[key]["status"] != "PASS"]
    return {"preprocessing_version": PREPROCESSING_VERSION, "status": FORMAL_READINESS_STATUS if not blocking else "BLOCKED", "formal_state": "READY_TO_START_SCRUM_109" if not blocking else "NOT_READY_FOR_FORMAL_SCRUM_109", "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "audit_version": av, "target_version": target.get("candidate_version", "UNKNOWN"), "split_manifest_version": sv, "gate_statuses": gates, "blocking_gates": blocking, "raw_data_modified": False}

def validate_readiness(readiness: Mapping[str, Any], mode: str) -> None:
    if mode == SMOKE_MODE: return
    if mode != FORMAL_MODE: raise MRIReadinessError(f"Unsupported mode: {mode}")
    gates = readiness.get("gate_statuses", {})
    missing = [key for key in REQUIRED_FORMAL_GATES if not isinstance(gates.get(key), Mapping) or gates[key].get("status") != "PASS"]
    if readiness.get("status") != FORMAL_READINESS_STATUS or missing: raise MRIReadinessError("Formal MRI derived-data generation is blocked. Close these gates first: " + ", ".join(missing or readiness.get("blocking_gates", ["UNKNOWN"])))

def load_target_mapping(path: Path, mode: str) -> dict[str, Any]:
    config = read_json(path)
    try: mapping = {int(key): int(value) for key, value in config.get("mapping", {}).items()}
    except (AttributeError, TypeError, ValueError) as exc: raise MRIReadinessError("Target mapping IDs must be integers.") from exc
    if set(mapping.values()) != {0, 1} or mapping.get(0) != 0 or mapping.get(1) != 1: raise MRIReadinessError("MRI mapping must preserve binary background=0 and pancreas=1.")
    if mode == FORMAL_MODE and config.get("status") != FORMAL_TARGET_STATUS: raise MRIReadinessError("Formal mode requires a target mapping whose status is FROZEN.")
    return {**config, "normalized_mapping": mapping}

def load_geometry_policy(path: Path, mode: str) -> dict[str, Any]:
    policy = read_json(path)
    if not policy.get("geometry_policy_version"): raise MRIReadinessError("Geometry policy requires geometry_policy_version.")
    if mode == FORMAL_MODE and policy.get("status") != "FROZEN": raise MRIReadinessError("Formal mode requires a FROZEN geometry policy.")
    return policy

def required_manifest_fields() -> tuple[str, ...]: return FULL_MANIFEST_FIELDS
def _text(row: Mapping[str, str], field: str, allow_none: bool = False) -> str:
    value = str(row.get(field, "")).strip()
    if not value or value == "UNKNOWN" or (value == "NONE" and not allow_none): raise MRIReadinessError(f"Frozen manifest has missing/unresolved {field}: {row.get('source_case_id', 'UNKNOWN')}")
    return value

def load_frozen_manifest(path: Path, target_version: str, geometry_policy_version: str | None = None) -> list[dict[str, str]]:
    """Validate entire frozen DEV/LOCKED manifest before filtering DEVELOPMENT."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle); missing = set(FULL_MANIFEST_FIELDS) - set(reader.fieldnames or []); rows = [{k: str(v or "").strip() for k, v in row.items()} for row in reader]
    if missing: raise MRIReadinessError(f"Frozen manifest is missing fields: {sorted(missing)}")
    if not rows: raise MRIReadinessError("Frozen manifest is empty.")
    for field in ("derived_case_id", "source_case_id"):
        values = [_text(row, field) for row in rows]
        if len(values) != len(set(values)): raise MRIReadinessError(f"Frozen manifest has duplicate {field} values.")
    constants = ("target_version", "split_manifest_version", "duplicate_policy_version", "geometry_policy_version", "source_dataset_version", "code_version")
    for field in constants:
        if len({_text(row, field) for row in rows}) != 1: raise MRIReadinessError(f"Frozen manifest must have one consistent {field}.")
    if rows[0]["target_version"] != target_version: raise MRIReadinessError("Frozen manifest target version does not match target config.")
    if geometry_policy_version and rows[0]["geometry_policy_version"] != geometry_policy_version: raise MRIReadinessError("Frozen manifest geometry policy does not match approved policy.")
    roles, folds = defaultdict(set), defaultdict(set)
    for row in rows:
        for field in ("derived_case_id", "source_case_id"):
            if not CASE_ID_PATTERN.fullmatch(_text(row, field)): raise MRIReadinessError(f"Unsafe {field}: {row[field]}")
        for field in ("patient_id", "dependency_group_id", "split_unit_id", "provenance_evidence_path", "geometry_review_evidence"): _text(row, field)
        duplicate = _text(row, "duplicate_group_id", True)
        if row["manifest_status"] != FORMAL_MANIFEST_STATUS: raise MRIReadinessError("Formal manifest contains a row that is not FROZEN.")
        if row["dataset_role"] not in {"DEVELOPMENT", "LOCKED_INTERNAL"}: raise MRIReadinessError(f"Unknown dataset role: {row['dataset_role']}")
        if row["technical_disposition"] not in ALLOWED_FORMAL_DISPOSITIONS or row["review_status"] != "RESOLVED": raise MRIReadinessError(f"Unresolved or non-eligible case: {row['source_case_id']}")
        if row["geometry_review_status"] not in {"APPROVED", "RESOLVED"}: raise MRIReadinessError(f"Geometry review is unresolved: {row['source_case_id']}")
        for field in ("source_image_sha256", "source_mask_sha256"):
            if not SHA256_PATTERN.fullmatch(_text(row, field)): raise MRIReadinessError(f"Frozen manifest has invalid {field}: {row['source_case_id']}")
        units = [row["patient_id"], row["dependency_group_id"], row["split_unit_id"]] + ([] if duplicate == "NONE" else [f"duplicate:{duplicate}"])
        for unit in units: roles[unit].add(row["dataset_role"]); folds[unit].add(row["cv_fold"])
        if row["dataset_role"] == "LOCKED_INTERNAL" and row["cv_fold"] not in {"LOCKED", "NOT_APPLICABLE"}: raise MRIReadinessError(f"Locked case has development fold: {row['source_case_id']}")
    if {row["dataset_role"] for row in rows} != {"DEVELOPMENT", "LOCKED_INTERNAL"}: raise MRIReadinessError("Full frozen manifest must contain both DEVELOPMENT and LOCKED_INTERNAL.")
    if crossing := [unit for unit, value in roles.items() if len(value) > 1]: raise MRIReadinessError(f"Patient/dependency/duplicate/split unit crosses roles: {crossing}")
    dev = [row for row in rows if row["dataset_role"] == "DEVELOPMENT"]
    if any(row["cv_fold"] not in {"0", "1", "2"} for row in dev) or {row["cv_fold"] for row in dev} != {"0", "1", "2"}: raise MRIReadinessError("Development folds must be exactly 0, 1, 2 and each non-empty.")
    if crossing := [unit for unit, value in folds.items() if len({fold for fold in value if fold in {"0", "1", "2"}}) > 1]: raise MRIReadinessError(f"Patient/dependency/duplicate/split unit crosses CV folds: {crossing}")
    return dev

def _smoke_ok(row: Mapping[str, str]) -> bool:
    disposition = str(row.get("technical_disposition", ""))
    review = str(row.get("review_status", "RESOLVED"))
    # The current audit calls duplicate groups by separate image/mask names;
    # accept neither representation when selecting a technical smoke case.
    duplicate = str(row.get("duplicate_group_id", row.get("duplicate_image_group_id", "")))
    mask_duplicate = str(row.get("duplicate_mask_group_id", ""))
    # An audit CSV without a review column may support only unflagged ELIGIBLE
    # cases.  ELIGIBLE_WITH_FLAG needs an explicit RESOLVED review.
    resolved = review == "RESOLVED" and (disposition == "ELIGIBLE" or "review_status" in row)
    return disposition in ALLOWED_FORMAL_DISPOSITIONS and resolved and duplicate in {"", "NONE"} and mask_duplicate in {"", "NONE"} and str(row.get("dataset_role", "DEVELOPMENT")) != "LOCKED_INTERNAL"

def discover_smoke_manifest(images_dir: Path, labels_dir: Path, case_ids: Iterable[str], target_version: str, audit_rows: Iterable[Mapping[str, str]] | None = None) -> list[dict[str, str]]:
    """Create a <=4 case smoke manifest; audit evidence excludes unsafe cases."""
    selected = list(case_ids)
    if not selected or len(selected) > 4 or len(selected) != len(set(selected)): raise MRIReadinessError("SMOKE mode requires one to four unique explicitly named cases.")
    lookup = {str(row.get("source_case_id", row.get("case_id", ""))): row for row in audit_rows or []}; rows=[]
    for case_id in selected:
        if not CASE_ID_PATTERN.fullmatch(case_id): raise MRIReadinessError(f"Unsafe smoke case ID: {case_id}")
        if audit_rows is not None and (case_id not in lookup or not _smoke_ok(lookup[case_id])): raise MRIReadinessError(f"SMOKE case is not audit-safe: {case_id}")
        image, mask = images_dir / f"{case_id}_0000.nii.gz", labels_dir / f"{case_id}.nii.gz"
        if not image.is_file() or not mask.is_file(): raise MRIReadinessError(f"Missing smoke image/mask pair for {case_id}")
        rows.append({"derived_case_id":case_id,"source_case_id":case_id,"patient_id":f"SMOKE_{case_id}","dependency_group_id":f"SMOKE_{case_id}","duplicate_group_id":"NONE","split_unit_id":f"SMOKE_{case_id}","dataset_role":"DEVELOPMENT","cv_fold":"NOT_ASSIGNED_SMOKE","source_image_path":str(image.resolve()),"source_mask_path":str(mask.resolve()),"source_image_sha256":sha256_path(image),"source_mask_sha256":sha256_path(mask),"technical_disposition":"ELIGIBLE","review_status":"RESOLVED","manifest_status":"SMOKE_ONLY","target_version":target_version,"split_manifest_version":"NOT_APPLICABLE_SMOKE","duplicate_policy_version":"NOT_APPLICABLE_SMOKE","geometry_policy_version":"SMOKE_EXACT_GEOMETRY_V1","source_dataset_version":"SMOKE_INPUT","code_version":"SMOKE","provenance_evidence_path":"SMOKE_ONLY","geometry_review_status":"APPROVED","geometry_review_evidence":"SMOKE_EXACT_GEOMETRY"})
    return rows

def resolve_source_path(value: str, manifest_path: Path | None) -> Path:
    path=Path(value); return path if path.is_absolute() or manifest_path is None else (manifest_path.parent/path).resolve()

def _geometry_issues(image: Any, mask: Any, row: Mapping[str,str], policy: Mapping[str,Any] | None, mode: str) -> list[str]:
    issues=[item for item in geometry_issues(image, mask) if item != "affine_mismatch"]
    if mode == SMOKE_MODE: return issues + (["affine_mismatch"] if not np.allclose(image.affine,mask.affine,rtol=0,atol=1e-6) else [])
    if policy is None: return issues+["missing_geometry_policy"]
    comp=geometry_comparison(image,mask); tol=policy.get("tolerances",{})
    for observed, maximum, label in ((comp.get("spacing_max_abs_difference_mm",0),tol.get("max_spacing_diff_mm",0),"spacing_exceeds_policy"),(comp.get("origin_displacement_mm",0),tol.get("max_origin_diff_mm",0),"origin_exceeds_policy"),(comp.get("direction_cosine_max_abs_difference",0),tol.get("max_direction_diff",0),"direction_exceeds_policy"),(comp.get("corner_displacement_max_mm",0),tol.get("max_corner_displacement_mm",0),"corner_displacement_exceeds_policy")):
        if float(observed)>float(maximum): issues.append(label)
    if comp.get("mask_sform_code",1)==0 and row.get("geometry_review_status") != "APPROVED": issues.append("header_geometry_requires_approved_review")
    return sorted(set(issues))

def inspect_source_pair(row: Mapping[str,str], manifest_path: Path|None, mapping:Mapping[int,int], geometry_policy:Mapping[str,Any]|None, mode:str) -> dict[str,Any]:
    image_path,mask_path=resolve_source_path(row["source_image_path"],manifest_path),resolve_source_path(row["source_mask_path"],manifest_path)
    if not image_path.is_file() or not mask_path.is_file(): raise MRIReadinessError(f"Missing source pair for {row['source_case_id']}")
    ih,mh=sha256_path(image_path),sha256_path(mask_path)
    if ih!=row["source_image_sha256"]: raise MRIReadinessError(f"RAW_SOURCE_HASH_CHANGED image: {row['source_case_id']}")
    if mh!=row["source_mask_sha256"]: raise MRIReadinessError(f"RAW_SOURCE_HASH_CHANGED mask: {row['source_case_id']}")
    try: image,mask=nib.load(str(image_path)),nib.load(str(mask_path)); data,maskdata=np.asanyarray(image.dataobj),np.asanyarray(mask.dataobj)
    except Exception as exc: raise MRIReadinessError(f"Unreadable source pair for {row['source_case_id']}: {type(exc).__name__}: {exc}") from exc
    issues=_geometry_issues(image,mask,row,geometry_policy,mode)
    if len(image.shape)!=3 or len(mask.shape)!=3: issues.append("unsupported_4d_or_non_3d")
    if not np.isfinite(data).all(): issues.append("nonfinite_image_values")
    if data.size==0 or float(np.nanstd(data))<=1e-12: issues.append("constant_or_near_zero_variance_image")
    labels,labelissues=validate_labels(maskdata); issues+=labelissues
    if set(labels)-set(mapping): issues.append("labels_not_covered_by_target_mapping")
    if issues: raise MRIReadinessError(f"Source validation failed for {row['source_case_id']}: {sorted(set(issues))}")
    return {"image_path":image_path,"mask_path":mask_path,"pre_source_image_sha256":ih,"pre_source_mask_sha256":mh,"image_content_sha256":content_digest(data,image.affine),"mask_content_sha256":content_digest(maskdata,mask.affine),"source_shape_xyz":list(image.shape),"source_spacing_mm_xyz":[float(x) for x in image.header.get_zooms()[:3]],"observed_labels":labels}

def write_target_mask(mask_path:Path,destination:Path,mapping:Mapping[int,int])->None:
    # Identity mapping must preserve decoded dtype as well as labels/geometry.
    # Kaggle can expand .nii.gz into .nii; recompress the original NIfTI instead
    # of manufacturing a uint8 mask, which changes its canonical fingerprint.
    if all(mapping.get(label)==label for label in mapping):
        if mask_path.suffixes[-2:]==[".nii",".gz"]:
            shutil.copy2(mask_path,destination)
        else:
            nib.save(nib.load(str(mask_path)),str(destination))
        return
    source=nib.load(str(mask_path)); original=np.asanyarray(source.dataobj); derived=np.full(original.shape,-1,dtype=np.int16)
    for old,new in mapping.items(): derived[original==old]=new
    if np.any(derived<0): raise MRIReadinessError(f"Target mapping does not cover all labels in {mask_path}")
    output=nib.Nifti1Image(derived,source.affine,source.header.copy()); output.set_data_dtype(np.uint8); nib.save(output,str(destination))

def write_image_channel(image_path:Path,destination:Path)->None:
    if image_path.suffixes[-2:]==[".nii",".gz"]: shutil.copy2(image_path,destination); return
    source=nib.load(str(image_path)); nib.save(nib.Nifti1Image(np.asanyarray(source.dataobj),source.affine,source.header.copy()),str(destination))

def build_nnunet_derivative(rows:list[dict[str,str]],target_config:Mapping[str,Any],output_root:Path,dataset_id:int,mode:str,project_root:Path|None=None,manifest_path:Path|None=None,geometry_policy:Mapping[str,Any]|None=None)->dict[str,Any]:
    """Build nnU-Net layout and verify source hashes both before and after writes."""
    if not 1<=dataset_id<=999: raise MRIReadinessError("nnU-Net dataset ID must be between 1 and 999.")
    if not rows: raise MRIReadinessError("No cases supplied for derived dataset creation.")
    sourcepaths=[resolve_source_path(row[key],manifest_path) for row in rows for key in ("source_image_path","source_mask_path")]; require_safe_output_root(output_root,sourcepaths,project_root)
    name=f"Dataset{dataset_id:03d}_PanSegAIMRIT2"; dataset=output_root/name; images,labels=dataset/"imagesTr",dataset/"labelsTr"; images.mkdir(parents=True); labels.mkdir(parents=True); generated=[]; mapping=target_config["normalized_mapping"]
    try:
      for row in sorted(rows,key=lambda r:r["derived_case_id"]):
        check=inspect_source_pair(row,manifest_path,mapping,geometry_policy,mode); case=row["derived_case_id"]; imageout,maskout=images/f"{case}_0000.nii.gz",labels/f"{case}.nii.gz"; write_image_channel(check["image_path"],imageout); write_target_mask(check["mask_path"],maskout,mapping)
        dimage,dmask=nib.load(str(imageout)),nib.load(str(maskout)); ddata=np.asanyarray(dmask.dataobj); values,issues=validate_labels(ddata)
        if issues or set(values)!={0,1}: raise MRIReadinessError(f"Derived target invalid for {case}: {issues or values}")
        if issues:=_geometry_issues(dimage,dmask,row,geometry_policy,mode): raise MRIReadinessError(f"Derived image/mask geometry invalid for {case}: {issues}")
        ic,mc=content_digest(np.asanyarray(dimage.dataobj),dimage.affine),content_digest(ddata,dmask.affine)
        if ic!=check["image_content_sha256"]: raise MRIReadinessError(f"Derived image content changed unexpectedly for {case}")
        if all(mapping.get(x)==x for x in mapping) and mc!=check["mask_content_sha256"]: raise MRIReadinessError(f"Identity-mapped derived mask content changed unexpectedly for {case}")
        generated.append({**row,**check,"derived_image_path":str(imageout.resolve()),"derived_mask_path":str(maskout.resolve()),"derived_image_sha256":sha256_path(imageout),"derived_mask_sha256":sha256_path(maskout),"derived_image_content_sha256":ic,"derived_mask_content_sha256":mc})
      for item in generated:
        if sha256_path(item["image_path"])!=item["pre_source_image_sha256"] or sha256_path(item["mask_path"])!=item["pre_source_mask_sha256"]: raise MRIReadinessError(f"RAW_SOURCE_HASH_CHANGED after derivative build: {item['source_case_id']}")
    except Exception: shutil.rmtree(output_root,ignore_errors=True); raise
    expected={row["derived_case_id"] for row in rows}; gotimages={released_case_id(p.name) for p in images.glob("*.nii.gz")}; gotmasks={released_case_id(p.name) for p in labels.glob("*.nii.gz")}
    if gotimages!=expected or gotmasks!=expected: shutil.rmtree(output_root,ignore_errors=True); raise MRIReadinessError("Derived membership mismatch; output was removed safely.")
    (dataset/"dataset.json").write_text(json.dumps({"name":name,"description":"PanSegAI T2 MRI pancreas-organ derived dataset","channel_names":{"0":"T2"},"labels":{"background":0,"pancreas":1},"numTraining":len(generated),"file_ending":".nii.gz"},indent=2)+"\n",encoding="utf-8")
    with (dataset/"derived_dataset_manifest.csv").open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(generated[0]),extrasaction="ignore"); writer.writeheader(); writer.writerows(generated)
    verification={"preprocessing_version":PREPROCESSING_VERSION,"mode":mode,"formal_state":"NOT_FORMAL_EVIDENCE" if mode==SMOKE_MODE else "FORMAL_DEVELOPMENT_ONLY","evidence_labels":list(SMOKE_EVIDENCE_LABELS) if mode==SMOKE_MODE else ["FORMAL_DEVELOPMENT_ONLY"],"dataset_dir":str(dataset.resolve()),"expected_case_count":len(expected),"actual_image_case_count":len(gotimages),"actual_mask_case_count":len(gotmasks),"target_version":target_config["target_version"],"geometry_policy_version":geometry_policy.get("geometry_policy_version","SMOKE_EXACT_GEOMETRY_V1") if geometry_policy else "SMOKE_EXACT_GEOMETRY_V1","raw_hashes_verified_pre_and_post_build":True,"raw_data_modified":False,"generated_at_utc":dt.datetime.now(dt.timezone.utc).isoformat(),"git_commit":git_revision(project_root)}
    (dataset/"membership_verification_v2.json").write_text(json.dumps(verification,indent=2)+"\n",encoding="utf-8"); return verification
