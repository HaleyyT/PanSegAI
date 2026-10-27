"""Re-score 100 original single-fold MRI validation masks; no model inference."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--handover',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.handover.resolve();replay=root/'replay_mri100';binding=json.loads((replay/'binding.json').read_text());assert binding['role']=='DEVELOPMENT_VALIDATION' and binding['n']==100
    from pansegai.inference.frozen import load_binding
    contract,_,_=load_binding(root/'mri100',check_runtime=True);assert contract['fold']==1 and contract['checkpoint_final_sha256']==binding['checkpoint_sha256']
    for name,digest in binding['files'].items():
        path=(replay/name).resolve()
        if not path.is_relative_to(replay) or sha(path)!=digest:raise ValueError('Replay input missing or changed: '+name)
    if a.out.exists():raise ValueError('Replay output already exists; preserve the earlier run.')
    a.out.mkdir(parents=True)
    from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    result=compute_metrics_on_folder(str(replay/'references'),str(replay/'predictions'),str(a.out/'nnunet_summary.json'),SimpleITKIO(),'.nii.gz',[1],num_processes=1,chill=False)
    rows=result['metric_per_case'];values=[next(iter(r['metrics'].values()))['Dice'] for r in rows];assert len(values)==100 and abs(float(np.mean(values))-binding['expected_original_mean_dice'])<1e-12
    report={'status':'PASS_REAL_SAVED_MASKS_AND_REFERENCES_RESCORED','role':'DEVELOPMENT_VALIDATION_NOT_LOCKED_OR_EXTERNAL','model':'MRI100_single_fold1','checkpoint_sha256':binding['checkpoint_sha256'],'n':100,'mean_dice':float(np.mean(values)),'median_dice':float(np.median(values)),'q25':float(np.quantile(values,.25)),'q75':float(np.quantile(values,.75)),'worst_dice':float(np.min(values)),'original_summary_sha256':binding['original_summary_sha256'],'same_nnunet_evaluator_version':'2.8.1','new_inference':False,'ensemble_result_relabelled':False}
    (a.out/'reproduced_row.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
