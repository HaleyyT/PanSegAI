"""Regenerate client evidence from existing development results; no inference."""
import argparse,csv,json
from pathlib import Path
from pansegai.evaluation.client_review import build_development_review

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['baseline','covariates','manifest','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--totalseg-run',type=Path);a=p.parse_args()
    if a.output.exists():p.error('Use a new output directory; existing evidence is not overwritten.')
    report,rows=build_development_review(baseline_path=a.baseline,covariates_path=a.covariates,manifest_path=a.manifest,totalseg_root=a.totalseg_run)
    a.output.mkdir(parents=True)
    pairs=report.pop('paired_rows',[])
    (a.output/'review.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name,values in [('merged_target_cases.csv',rows),('paired_comparison.csv',pairs)]:
        if values:
            with (a.output/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    print(f"Verified development evidence: {len(rows)} baseline cases, {len(pairs)} comparator pairs; {a.output}")
if __name__=='__main__':main()
