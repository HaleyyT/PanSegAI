"""Verify the extracted private archive inventory without inference or networking."""
from pathlib import Path
import argparse,hashlib,json
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args();root=a.release.resolve();record=json.loads((root/'INVENTORY.json').read_text());errors=[]
for name,row in record['files'].items():
 f=(root/name).resolve()
 if not f.is_relative_to(root) or not f.is_file():errors.append({'file':name,'error':'missing_or_unsafe_path'});continue
 if f.stat().st_size!=row['bytes'] or hashlib.file_digest(f.open('rb'),'sha256').hexdigest()!=row['sha256']:errors.append({'file':name,'error':'changed'})
print(json.dumps({'status':'PASS' if not errors else 'FAILED','files_checked':len(record['files']),'errors':errors,'model_inference':False},indent=2));raise SystemExit(1 if errors else 0)
