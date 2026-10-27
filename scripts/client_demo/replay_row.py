"""Rescore a complete saved results-table row with its original frozen scorer."""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import math


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def replay(root, output):
    import nibabel as nib
    import numpy as np
    record=json.loads((root/'replay.json').read_text())
    for name,expected in record['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path)!=expected:
            raise ValueError(f'Replay artifact differs from its frozen identity: {name}')
    spec=importlib.util.spec_from_file_location('frozen_client_evaluator',root/'final_evaluation.py')
    evaluator=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluator)
    with (root/'case_metrics.csv').open(newline='') as f: expected=list(csv.DictReader(f))
    if len({r['case_id'] for r in expected})!=len(expected):raise ValueError('Duplicate replay cases.')
    rows=[]
    for original in expected:
        case=original['case_id']
        reference=nib.load(root/f'references/{case}.nii.gz');prediction=nib.load(root/f'predictions/{case}.nii.gz')
        evaluator.validate_grid(reference,prediction,record['profile']['affine_tolerance_mm'])
        measured=evaluator.mask_metrics(evaluator.binary(np.asanyarray(prediction.dataobj),record['profile']['prediction_mapping']),
            evaluator.binary(np.asanyarray(reference.dataobj),record['profile']['reference_mapping']),reference.affine)
        for metric in ['dice','precision','recall','fp_ml','fn_ml','hd95_mm']:
            target=float(original[metric]) if original[metric] not in {'','None','nan'} else None
            value=measured[metric]
            if (target is None)!=(value is None) or (target is not None and not math.isclose(value,target,rel_tol=0,abs_tol=1e-8)):
                raise ValueError(f'{case}: {metric} differs from the saved table row.')
        rows.append({**original,**measured,'status':'SCORED'})
    result=evaluator.summarise(rows,record['profile']['statistics'])
    result['replay_status']='PASS';result['scope']='Saved predictions rescored; no model inference was performed.'
    result['original_run_id']=record['run_id'];result['evaluator_sha256']=digest(root/'final_evaluation.py')
    dice=result['metrics']['dice'];dice['iqr']=dice['q75']-dice['q25']
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(f"Reproduced {len(rows)} cases: Dice median={dice['median']:.6f}, IQR={dice['iqr']:.6f}, worst={dice['min']:.6f}, mean={dice['conditional_mean']:.6f}")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error('Output already exists.')
    try:replay(a.bundle.resolve(),a.out)
    except (OSError,ValueError,KeyError) as exc:p.exit(2,f'Replay refused: {exc}\n')


if __name__=='__main__':main()
