"""Add a complete existing MRI evaluation row to a handover; no inference."""
from pathlib import Path
import argparse
import csv
import json
import shutil
from package_mri import sha, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','run','references','evaluator']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();root=a.bundle/'replay'
    if root.exists():p.error('Replay package already exists.')
    contract=json.loads((a.run/'run_contract.json').read_text())
    freeze=json.loads((a.bundle/'evidence/model_freeze.json').read_text())
    if sha(a.evaluator)!=freeze['runtime_sha256']:p.error('Evaluator differs from the original model/evaluation freeze.')
    selected=next(m for m in freeze['models'] if m['model_id']==contract['model_id'])
    if {x['sha256'] for x in selected['artifacts']}!={x['sha256'] for x in contract['model_spec']['artifacts']}:
        p.error('Saved results table row used different model artifacts.')
    if contract['status']!='COMPLETE_ACCOUNTING':p.error('A complete original run is required.')
    with (a.run/'case_metrics.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    if not rows or any(r['status']!='SCORED' for r in rows):p.error('Every expected case must have complete accounting.')
    root.mkdir();(root/'references').mkdir();(root/'predictions').mkdir()
    for row in rows:
        case=row['case_id'];reference=a.references/f'{case}.nii.gz';prediction=a.run/f'cases/{case}/prediction/case.nii.gz'
        if sha(reference)!=row['reference_sha256'] or sha(prediction)!=row['prediction_sha256']:
            p.error(f'Original reference/prediction hash mismatch for {case}.')
        shutil.copy2(reference,root/f'references/{case}.nii.gz');shutil.copy2(prediction,root/f'predictions/{case}.nii.gz')
    for name in ['run_contract.json','case_metrics.csv','summary.json']:shutil.copy2(a.run/name,root/name)
    shutil.copy2(a.evaluator,root/'final_evaluation.py')
    write(root/'replay.json',{'schema_version':1,'run_id':contract['run_id'],'profile':contract['profile'],
        'files':{str(f.relative_to(root)).replace('\\','/'):sha(f) for f in sorted(root.rglob('*')) if f.is_file()}})
    handover=json.loads((a.bundle/'handover.json').read_text())
    handover['files']={str(f.relative_to(a.bundle)).replace('\\','/'):sha(f) for f in sorted(a.bundle.rglob('*')) if f.is_file() and f.name!='handover.json'}
    write(a.bundle/'handover.json',handover)
    print(f'Packaged {len(rows)} exact saved predictions and references; no inference.')


if __name__=='__main__':main()
