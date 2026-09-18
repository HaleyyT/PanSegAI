#!/usr/bin/env python3
"""Write the reproducible SCRUM-108 MRI handoff status from approved inputs."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from pansegai.experiments.mri_week7_contract import scrum_108_handoff_status, validate_mri_week7_contract

ROOT = Path(__file__).resolve().parents[1]
def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=ROOT / "configs/experiments/mri_week7_data_role_contract_v1.json")
    parser.add_argument("--audit", type=Path, default=ROOT / "reports/data_audit/pansegdata_t2/dataset_summary_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/preprocessing/pansegdata_t2/scrum_108_handoff_readiness_v1.json")
    args=parser.parse_args()
    contract, audit=json.loads(args.contract.read_text()), json.loads(args.audit.read_text())
    issues=validate_mri_week7_contract(contract)
    if issues: raise SystemExit("Invalid SCRUM-107 contract: " + "; ".join(issues))
    result=scrum_108_handoff_status(contract,audit) | {"contract_path":str(args.contract),"audit_path":str(args.audit)}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
