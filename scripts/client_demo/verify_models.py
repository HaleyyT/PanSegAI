"""Check private handover integrity and model/runtime bindings without inference."""
import argparse
import hashlib
import json
from pathlib import Path
from pansegai.cli.client import preflight
from pansegai.inference.pretrained import load_binding

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--handover',type=Path,required=True);p.add_argument('--comparators',action='store_true');a=p.parse_args();root=a.handover.expanduser().resolve()
    manifest=json.loads((root/'handover.json').read_text())
    for name,digest in manifest['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=digest:raise ValueError('Handover asset changed: '+name)
    result=preflight(root/'routes.json')
    if a.comparators:
        for modality in ['CT','MRI_T2']:load_binding(root/'totalsegmentator',modality)
        result['comparator_assets_runtime']='BOTH_TASKS_PASS'
    result['accuracy_or_full_client_acceptance_NOT_claimed']=True;print(json.dumps(result,indent=2))
if __name__=='__main__':main()
