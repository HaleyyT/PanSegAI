#!/usr/bin/env python3
"""Report saved MRI OOF main/sensitivity analyses and all-metric case distributions."""
import argparse,csv,hashlib,html,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pansegai.evaluation.meeting_review import build_mri_review,METRICS,ARMS,MRI_FLAGS

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def run(a):
 source=json.loads(a.input.read_text());manifest=list(csv.DictReader(a.manifest.open()))
 inventory_path=a.preprocessing_root/'artifact_integrity.json'
 inventory=json.loads(inventory_path.read_text())
 if sha(a.manifest)!=inventory['frozen_protocol/manifest.csv']:raise ValueError('Preprocessing manifest identity mismatch')
 if source.get('scope')!='COMPLETE_DEVELOPMENT_OOF_NOT_EXTERNAL' or source.get('case_count')!=300:raise ValueError('Complete300 saved development comparison required')
 frozen=[r for r in manifest if r['dataset_role']=='DEVELOPMENT' and r['manifest_status']=='FROZEN' and r['technical_disposition'] in {'ELIGIBLE','ELIGIBLE_WITH_FLAG'}]
 if len(frozen)!=300 or len({r['derived_case_id'] for r in frozen})!=300:raise ValueError('Frozen300 development manifest required')
 if any(r['target_version']!='pansegai_mri_source_pancreas_t2_v1' for r in frozen):raise ValueError('Unexpected MRI target version')
 folds={r['derived_case_id']:int(r['cv_fold']) for r in frozen}
 report=build_mri_review(source['cases'],folds);report['source_hashes']={str(p):sha(p) for p in [a.input,a.manifest,inventory_path]}
 report['reference_target']='Released binary MRI pancreas masks0/1, unchanged'
 report['client_instruction']='15 October meeting21:44–22:38 main all cases and separate sensitivity excluding3 flags;22:50–23:49 retain metrics/standards, distributions, best/worst cases, CPU runtime'
 report['comparator_pretraining_overlap']=source['comparator_pretraining_overlap']
 details=json.loads(a.baseline_details.read_text());lookup={r['case_id']:r for r in details['cases']}
 if set(lookup)!=set(folds):raise ValueError('Baseline path details must cover exact300 cases')
 verified={};pairs={r['case_id']:r for r in source['cases']}
 for case in sorted(folds):
  reference=Path(lookup[case]['reference_path']);nn=Path(lookup[case]['prediction_path']);ts=a.totalseg_root/'cases'/case/'pancreas.nii.gz'
  for path,expected in [(reference,pairs[case]['nnunet']['reference_sha256']),(nn,pairs[case]['nnunet']['prediction_sha256']),(ts,pairs[case]['totalsegmentator']['prediction_sha256'])]:
   if path not in verified:verified[path]=sha(path)
   if verified[path]!=expected:raise ValueError('Saved input differs: '+str(path))
  if pairs[case]['nnunet']['reference_sha256']!=pairs[case]['totalsegmentator']['reference_sha256']:raise ValueError('Unequal reference identity')
 report['saved_file_hash_verification']={'status':'PASS','files':len(verified),'no_new_accuracy_inference':True}
 a.out.mkdir(parents=True,exist_ok=False)
 (a.out/'review.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 with (a.out/'paired_case_deltas.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=['case_id','fold','centre','excluded_in_sensitivity_only',*METRICS]);writer.writeheader()
  for r in report['cases']:writer.writerow({**{k:r[k] for k in ['case_id','fold','centre','excluded_in_sensitivity_only']},**{m:r['nnunet'][m]-r['totalsegmentator'][m] if all(r[x][m] is not None for x in ARMS) else None for m in METRICS}})
 fig,axes=plt.subplots(4,2,figsize=(12,15));colours={'nnunet':'#087e8b','totalsegmentator':'#7054b7'}
 for ax,metric in zip(axes.flat,METRICS):
  for arm in ARMS:
   for sensitivity,style in [(False,'-'),(True,'--')]:
    vals=sorted(r[arm][metric] for r in report['cases'] if (not sensitivity or not r['excluded_in_sensitivity_only']) and r[arm][metric] is not None)
    if vals:ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),style,color=colours[arm],label=arm+(' · 297 sensitivity' if sensitivity else ' · 300 primary'))
  ax.set_title(metric);ax.set_ylabel('Defined-case cumulative fraction');ax.grid(alpha=.2)
 axes.flat[-1].axis('off');handles,labels=axes.flat[0].get_legend_handles_labels();axes.flat[-1].legend(handles,labels,loc='center');fig.suptitle('MRI development: original references retained · no model change');fig.tight_layout();fig.savefig(a.out/'metric_distributions.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(4,2,figsize=(12,15))
 for ax,metric in zip(axes.flat,METRICS):
  values=[(i,r['nnunet'][metric]-r['totalsegmentator'][metric],r['excluded_in_sensitivity_only']) for i,r in enumerate(report['cases']) if all(r[x][metric] is not None for x in ARMS)]
  ax.scatter([v[0] for v in values],[v[1] for v in values],s=9,c=['#c64d45' if v[2] else '#087e8b' for v in values]);ax.axhline(0,color='#444',lw=.8);ax.set_title(metric+' · nnU-Net minus TotalSegmentator');ax.set_xlabel('Case order (ID-sorted; see CSV)');ax.grid(alpha=.2)
 axes.flat[-1].axis('off');axes.flat[-1].text(.05,.5,'Red: three flagged references\nDirection depends on metric.\nThese are baseline/comparator differences,\nnot a PanSegAI improvement.',va='center');fig.tight_layout();fig.savefig(a.out/'paired_case_deltas.png',dpi=150);plt.close(fig)
 # Deterministic best/worst Dice plus worst-boundary cases, all from development.
 selection=[]
 for arm in ARMS:
  for metric,rank in [('dice','best'),('dice','worst'),('hd95_mm','worst')]:
   for item in report['primary']['arms'][arm][metric][rank][:2]:
    if item['case_id'] not in selection:selection.append(item['case_id'])
 import nibabel as nib
 overlays=[];skipped=[]
 for case in selection:
  image=a.preprocessing_root/'nnUNet_raw/Dataset902_PanSegAIMRIT2/imagesTr'/(case+'_0000.nii.gz')
  if not image.exists():skipped.append({'case_id':case,'reason':'Original image not acquired locally; no substitute or fabricated overlay'});continue
  if sha(image)!=inventory.get(image.relative_to(a.preprocessing_root).as_posix()):
   skipped.append({'case_id':case,'reason':'Downloaded image does not match sealed preprocessing artifact hash; refused for display'});continue
  ref=Path(lookup[case]['reference_path']);paths=[image,ref,Path(lookup[case]['prediction_path']),a.totalseg_root/'cases'/case/'pancreas.nii.gz'];images=[nib.load(p) for p in paths]
  if any(x.shape!=images[0].shape or not np.allclose(x.affine,images[0].affine,atol=1e-4,rtol=0) for x in images[1:]):raise ValueError('Overlay native geometry mismatch: '+case)
  # Canonical reorientation is display-only and identical for image/reference/predictions.
  arrays=[np.asarray(nib.as_closest_canonical(x).dataobj) for x in images];mask=arrays[1]>0;z=int(np.argmax(mask.sum(axis=(0,1))));im=arrays[0][:,:,z];lo,hi=np.percentile(im,[1,99])
  fig,axs=plt.subplots(1,3,figsize=(12,4))
  for ax,title,pred in zip(axs,['MRI + reference','nnU-Net + reference','TotalSegmentator + reference'],[None,arrays[2],arrays[3]]):
   ax.imshow(np.rot90(im),cmap='gray',vmin=lo,vmax=hi);ax.contour(np.rot90(mask[:,:,z]),levels=[.5],colors=['#32df94'],linewidths=.8)
   if pred is not None and pred[:,:,z].any():ax.contour(np.rot90(pred[:,:,z]>0),levels=[.5],colors=['#ff59ca'],linewidths=.8)
   ax.set_title(title);ax.axis('off')
  fig.suptitle(case+(' · flagged reference' if case in MRI_FLAGS else '')+' · fixed display slice: largest reference area; green=reference, pink=prediction');fig.tight_layout();name=case+'_paired_overlay.png';fig.savefig(a.out/name,dpi=140);plt.close(fig);overlays.append({'case_id':case,'image':name,'canonical_slice':z})
 (a.out/'overlay_accounting.json').write_text(json.dumps({'selection':'Top2 best/worst Dice and worst HD95 for each arm; deterministic union; display slice=max reference foreground area','requested':selection,'rendered':overlays,'unavailable_original_images':skipped},indent=2))
 summary=[]
 for metric in METRICS:
  for arm in ARMS:
   main=report['primary']['arms'][arm][metric];sens=report['sensitivity_excluding_three_flags']['arms'][arm][metric]
   fmt=lambda value:'Undefined' if value is None else f'{value:.6f}'
   summary.append(f'<tr><td>{metric}</td><td>{arm}</td><td>{fmt(main["mean"])}</td><td>{fmt(sens["mean"])}</td><td>{main["n_defined"]}/300</td><td>{sens["n_defined"]}/297</td></tr>')
 rank_html=[]
 for arm in ARMS:
  for metric in METRICS:
   m=report['primary']['arms'][arm][metric];rank_html.append('<details><summary>'+html.escape(arm+' · '+metric+' · best/worst')+'</summary><pre>'+html.escape(json.dumps({'best':m['best'],'worst':m['worst']},indent=2))+'</pre></details>')
 body='''<!doctype html><meta charset="utf-8"><title>PanSegAI · client development review</title><style>body{font:16px system-ui;max-width:1150px;margin:40px auto;padding:0 20px;color:#193340;background:#f4f8fa}h1,h2{color:#086e7a}table{border-collapse:collapse;width:100%;background:white}th,td{padding:9px;border-bottom:1px solid #d5dfe5;text-align:left}img{max-width:100%}details{padding:10px;background:white;margin:8px 0}pre{white-space:pre-wrap}aside{border-left:4px solid #8662bb;padding:15px;background:white}</style><h1>MRI development review · 15 October 2026</h1><aside>Primary: all300 cases. Sensitivity:297, excluding only MCF_0071, MCF_0168 and AHN_0001. Published masks unchanged. Cohort-composition differences are not model improvement. All saved prediction/reference hashes reverified. No new accuracy inference, external evaluation or model promotion.</aside><h2>All metrics: mean and defined-case accounting</h2><table><tr><th>Metric</th><th>Model</th><th>Primary300</th><th>Sensitivity297</th><th>Defined primary</th><th>Defined sensitivity</th></tr>'''+''.join(summary)+'''</table><h2>Distributions</h2><img src="metric_distributions.png"><h2>Every-case comparison</h2><img src="paired_case_deltas.png"><p>All numeric differences, IDs and flags: <a href="paired_case_deltas.csv">CSV</a>. Full fold/source summaries and defined/undefined counts: <a href="review.json">JSON</a>. These comparisons do not certify independent patients, unseen-centre generalisation or TotalSegmentator non-exposure.</p><h2>Best and worst cases for every metric</h2>'''+''.join(rank_html)+'''<h2>Paired overlays available locally</h2><p>Missing original images are listed explicitly in <a href="overlay_accounting.json">overlay accounting</a>; they are not omitted from quantitative results. Green=reference; pink=prediction. Views are diagnostic, not clinical adjudication.</p>'''+''.join('<h3>'+html.escape(x['case_id'])+'</h3><img src="'+x['image']+'">' for x in overlays)+'''<h2>CPU timing</h2><p>CPU-based timing is reported separately with hardware, TTA, model and time scope. GPU timing is not relabelled CPU. The current three-case convenience-sample rehearsal uses the deployed single-fold/TTA-off policy; full-TTA OOF accuracy above is a different inference policy.</p>'''
 (a.out/'index.html').write_text(body)
 print('MRI review complete:',report['primary']['n'],'primary /',report['sensitivity_excluding_three_flags']['n'],'sensitivity;',len(verified),'files reverified;',len(overlays),'overlays /',len(skipped),'originals unavailable')
 print(json.dumps({cohort:{arm:report[cohort]['arms'][arm]['dice']['mean'] for arm in ARMS} for cohort in ['primary','sensitivity_excluding_three_flags']},indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['input','manifest','baseline-details','totalseg-root','preprocessing-root','out']:p.add_argument('--'+name,type=Path,required=True)
 run(p.parse_args())
