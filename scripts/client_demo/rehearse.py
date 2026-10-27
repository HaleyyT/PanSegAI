r"""Repeatable CPU MRI client demo. Every step gets a log and explicit status.

Windows: .venv-client\Scripts\python scripts/client_demo/rehearse.py --bundle ... --out ...
macOS/Linux: .venv-client/bin/python scripts/client_demo/rehearse.py --bundle ... --out ...
"""
from pathlib import Path
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import os
import platform
import subprocess
import sys
import time


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--skip-inference',type=Path,help='Verify a previous metadata file instead; fresh inference will be NOT_EVALUATED.')
    a=p.parse_args();bundle=a.bundle.resolve();out=a.out.resolve()
    if out.exists():p.error('Use a new output folder; prior runs are never overwritten.')
    out.mkdir(parents=True)
    os.environ.setdefault('MPLCONFIGDIR',str(out/'plot-cache'))
    report={'schema_version':1,'status':'IN_PROGRESS','scope':'Client CPU MRI technical rehearsal; no anatomical-accuracy guarantee.',
        'platform':platform.platform(),'python':sys.version,'steps':{},'offline_scope':'Python network-denial hook in inference and its Python children; also disable Wi-Fi/network for the live demo.',
        'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    import pansegai
    package_root=Path(pansegai.__file__).parent
    report['installed_source_sha256']={str(f.relative_to(package_root)).replace('\\','/'):sha(f) for f in sorted(package_root.rglob('*.py'))}
    report['rehearsal_script_sha256']=sha(Path(__file__))
    def step(name,action):
        print(f'\n{name}…',flush=True);started=time.perf_counter()
        try:
            value=action();report['steps'][name]={'status':'PASS','seconds':round(time.perf_counter()-started,3),'details':value};print('PASS',flush=True)
            return value
        except Exception as exc:
            report['steps'][name]={'status':'FAIL','error':str(exc),'seconds':round(time.perf_counter()-started,3)};print(f'FAIL: {exc}',flush=True)
        finally:(out/'acceptance.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    def verify_bundle():
        record=json.loads((bundle/'handover.json').read_text())
        for name,digest in record['files'].items():
            path=(bundle/name).resolve()
            if not path.is_relative_to(bundle) or sha(path)!=digest:raise ValueError(f'Handover hash mismatch: {name}')
        from pansegai.inference.mri_release import load_release_policy
        load_release_policy(bundle/'mri_release_policy.json',bundle/'fold_0')
        return {'case_id':record['case_id'],'assets':len(record['files']),'handover_sha256':sha(bundle/'handover.json')}
    if step('Handover_and_training_exclusion',verify_bundle) is None:
        report['status']='FAILED_PREFLIGHT'
        (out/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n')
        return 1
    import pansegai.runtime_offline as offline
    env=os.environ.copy();env['PANSEGAI_OFFLINE']='1'
    env['PYTHONPATH']=str(Path(offline.__file__).parent)+os.pathsep+env.get('PYTHONPATH','')
    env['PANSEGAI_ROUTES_CONFIG']=str(bundle/'routes.json');env['nnUNet_compile']='false'
    env['PYTHONUTF8']='1';env['PYTHONIOENCODING']='utf-8'
    env['OMP_NUM_THREADS']='4';env['MKL_NUM_THREADS']='4';env['CUDA_VISIBLE_DEVICES']=''
    env['MPLCONFIGDIR']=str(out/'plot-cache')
    try:
        code_root=Path(__file__).resolve().parents[2]
        commit=subprocess.check_output(['git','-C',str(code_root),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        dirty=subprocess.run(['git','-C',str(code_root),'diff','--quiet'],check=False).returncode!=0
        env['PANSEGAI_CODE_REVISION']=commit+('+dirty' if dirty else '')
    except (OSError,subprocess.CalledProcessError):env['PANSEGAI_CODE_REVISION']='NO_GIT_METADATA; see installed_source_sha256'
    report['code_revision']=env['PANSEGAI_CODE_REVISION']
    cli=Path(sys.executable).parent/('pansegai.exe' if os.name=='nt' else 'pansegai')
    def command(args,log):
        with (out/log).open('w',encoding='utf-8') as f:
            result=subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,env=env)
        return result.returncode
    def guard_probe():
        code=command([sys.executable,'-c',"import os,socket; assert os.environ.get('PANSEGAI_OFFLINE_GUARD_ACTIVE')=='1'; socket.create_connection(('example.com',443))"],'offline-probe.log')
        text=(out/'offline-probe.log').read_text()
        if code==0 or 'Python network access is disabled' not in text:raise ValueError('Offline denial hook did not block the probe.')
        return 'External Python socket attempt was blocked before connection.'
    guard_ok=step('Offline_guard',guard_probe) is not None
    def rejects():
        import nibabel as nib
        import numpy as np
        rows=[]
        for name,shape,declared in [('uncertain_modality',(3,4,5),False),('unsupported_4d',(3,4,5,2),True)]:
            image=out/(name+'.nii.gz');nib.save(nib.Nifti1Image(np.arange(np.prod(shape),dtype=np.float32).reshape(shape),np.eye(4)),image)
            if declared:(out/(name+'.json')).write_text(json.dumps({'schema_version':1,'modality':'MRI_T2','input_sha256':sha(image)}))
            target=out/(name+'_result');code=command([cli,image,'--out',target],name+'.log')
            if code!=2 or list(target.glob('*_pancreas.*')):raise ValueError(f'{name} did not reject cleanly.')
            rows.append({'input':name,'exit_code':code,'error':(out/(name+'.log')).read_text().strip()})
        return rows
    step('Reject_invalid_inputs',rejects)
    inference=out/'inference';metadata=inference/'scan_pancreas.json'
    def infer():
        args=[cli,bundle/'demo/scan.nii.gz','--out',inference]
        (out/'command.json').write_text(json.dumps({'argv':list(map(str,args)),'device':'cpu','routes_sha256':sha(bundle/'routes.json')},indent=2))
        if command(args,'inference.log')!=0:raise ValueError('Inference failed; see inference.log. Continue with the saved-results replay.')
        return {'metadata':str(metadata),'log':'inference.log','fresh_inference':True}
    if a.skip_inference:
        metadata=a.skip_inference.resolve();report['steps']['CPU_MRI_inference']={'status':'NOT_EVALUATED','reason':'Saved-run verification explicitly requested; no fresh inference.'}
    elif guard_ok:step('CPU_MRI_inference',infer)
    else:report['steps']['CPU_MRI_inference']={'status':'NOT_EVALUATED','reason':'Offline guard failed; inference was not started.'}
    def geometry():
        from pansegai.evaluation.acceptance import verify_saved_run
        from pansegai.inference.demo import prediction_metrics
        result=verify_saved_run(metadata)
        m=json.loads(metadata.read_text())
        if m.get('resolved_device')!='cpu' or m.get('modality')!='MRI_T2':raise ValueError('Expected an actual MRI CPU run.')
        # Older saved runs may predate this field; they cannot prove this rehearsal's offline policy.
        if m.get('network_policy') not in {None,'PYTHON_NETWORK_DENIED'}:raise ValueError('Run records a conflicting network policy.')
        if m['input']['sha256']!=sha(bundle/'demo/scan.nii.gz'):raise ValueError('Wrong input case.')
        declared=m.get('modality_declaration',{})
        if declared.get('source')!='IMAGE_BOUND_USER_DECLARATION':raise ValueError('Missing image-bound acquisition declaration.')
        from pansegai.inference.mri_release import load_release_policy
        policy=load_release_policy(bundle/'mri_release_policy.json',bundle/'fold_0')
        actual={str(x['fold']):x['checkpoint_sha256'] for x in m['backend'].get('members',[])}
        if actual!=policy['checkpoint_sha256'] or m['backend'].get('test_time_augmentation_enabled') is not True:raise ValueError('Checkpoint/TTA recipe mismatch.')
        measured=prediction_metrics(Path(m['output']['mask_path']))
        if measured['prediction_volume_ml']!=m['prediction_measurements']['prediction_volume_ml']:raise ValueError('Recorded mask volume mismatch.')
        result['measurements']=measured;result['checkpoint_hashes']=actual
        (out/'geometry-verification.json').write_text(json.dumps(result,indent=2))
        with (out/'run_registry.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['case_id','modality','device','runtime_seconds','checkpoint_hashes','metadata_sha256','accuracy_status']);w.writeheader()
            w.writerow({'case_id':json.loads((bundle/'handover.json').read_text())['case_id'],'modality':'MRI_T2','device':'cpu','runtime_seconds':m['runtime_seconds']['total_until_metadata'],'checkpoint_hashes':json.dumps(actual),'metadata_sha256':sha(metadata),'accuracy_status':'See reference score; technical PASS is not anatomical correctness.'})
        return result
    step('Geometry_volume_identity',geometry)
    def views():
        from pansegai.inference.demo import render_demo_views
        from pansegai.visualization.surface import export_surface_html
        m=json.loads(metadata.read_text());mask=Path(m['output']['mask_path'])
        render_demo_views(image_path=bundle/'demo/scan.nii.gz',prediction_path=mask,reference_path=bundle/'demo/reference.nii.gz',output_dir=out/'overlays',title='Fresh CPU MRI client replay',target_name='Source pancreas',label_names={1:'pancreas'},run_metadata_path=metadata)
        export_surface_html(mask,out/'prediction-3d.html')
        return {'slices':'overlays/index.html','surface':'prediction-3d.html'}
    step('Original_space_overlays_and_3D',views)
    def reference_score():
        import importlib.util
        import nibabel as nib
        import numpy as np
        spec=importlib.util.spec_from_file_location('frozen_live_scorer',bundle/'replay/final_evaluation.py')
        scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
        m=json.loads(metadata.read_text());pred=nib.load(m['output']['mask_path']);ref=nib.load(bundle/'demo/reference.nii.gz')
        scorer.validate_grid(ref,pred,1e-5)
        result=scorer.mask_metrics(scorer.binary(np.asanyarray(pred.dataobj),{'0':0,'1':1}),scorer.binary(np.asanyarray(ref.dataobj),{'0':0,'1':1}),ref.affine)
        result['scope']='Actual CPU replay versus original source reference; no tuning or mask edits.'
        (out/'fresh-case-reference-score.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    step('Fresh_case_reference_score',reference_score)
    def evaluation():
        from replay_row import replay
        return replay(bundle/'replay',out/'reproduced-table-row.json')
    step('Reproduce_saved_results_table_row',evaluation)
    report['packages']={name:version(name) for name in ['pansegai','torch','nnunetv2','numpy','scipy','nibabel']}
    report['status']='PASS' if all(v['status']=='PASS' for v in report['steps'].values()) else 'INCOMPLETE_OR_FAILED'
    (out/'acceptance.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(f"\n{report['status']}: {out/'acceptance.json'}",flush=True)
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
