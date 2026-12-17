"""Native build6 software evidence; no trained-model inference or installation."""
from pathlib import Path
import datetime,json,os,subprocess,sys,uuid,hashlib
ROOT=Path(__file__).resolve().parents[2]
NODE_SHA256='d702daa815eabbff763c7d3808e235cf031cf2ca70211b56847bc72f51e240e5'

def verification_environment(root):
 """Restore only the byte-verified, setup-owned private Node for child QA."""
 bootstrap=json.loads((root/'.pansegai-bootstrap.json').read_text(encoding='utf-8-sig'))
 record=bootstrap['node'];node=Path(record['executable'])
 if (record.get('ready') is not True or not node.is_absolute() or node.is_symlink()
     or not node.is_file() or record.get('executable_sha256')!=NODE_SHA256):
  raise ValueError('The setup-owned Node runtime is missing or changed. Run SETUP.cmd first.')
 with node.open('rb') as stream:
  if hashlib.file_digest(stream,'sha256').hexdigest()!=NODE_SHA256:
   raise ValueError('Private Node SHA256 differs from the pinned runtime; not executed.')
 environment=os.environ.copy()
 for key in ('PYTHONPATH','PYTHONHOME','PANSEGAI_OFFLINE','PANSEGAI_ROUTES_CONFIG','PANSEGAI_PROGRESS_FILE'):
  environment.pop(key,None)
 environment.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
 environment['PATH']=str(node.parent)+os.pathsep+environment.get('PATH','')
 for args,expected in [([str(node),'--version'],'v24.22.1'),([str(node),'-p','process.arch'],'x64')]:
  result=subprocess.run(args,capture_output=True,text=True,env=environment,timeout=15)
  if result.returncode or result.stdout.strip()!=expected:
   raise ValueError('Private Node version/architecture probe failed; QA was not started.')
 return environment

def main():
 if os.name!='nt':
  print('Run VERIFY_WINDOWS.cmd on Windows after SETUP.cmd.');return 2
 if Path(sys.prefix).resolve()!= (ROOT/'.venv-client').resolve():
  print('Use the setup-owned Windows environment.');return 2
 from pansegai.cli.local_setup import managed_routes
 if managed_routes() is None:raise ValueError('Managed setup is not ready.')
 delivery=json.loads((ROOT/'WINDOWS_DELIVERY.json').read_text())
 if delivery.get('candidate_build')!=6:raise ValueError('Expected build6; no fallback to another installation.')
 environment=verification_environment(ROOT)
 folder=ROOT/'client-logs'/('build6-verification-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);folder.mkdir(parents=True)
 commands=[('native-launcher',[sys.executable,'-m','pytest','tests/unit/test_windows_delivery_guard.py','-q','--junitxml='+str(folder/'native-launcher.xml')]),('software-qa',[sys.executable,str(ROOT/'run_tests.py'),'--assets-dir',str(ROOT/'assets/client-assets-20261028.1'),'--mutations','--out',str(folder/'qa')])]
 records=[]
 for name,args in commands:
  print('Running '+name+'; evidence: '+str(folder),flush=True)
  with (folder/(name+'.log')).open('w',encoding='utf-8') as log:
   result=subprocess.run(args,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
  records.append({'stage':name,'returncode':result.returncode,'log':name+'.log'})
  if result.returncode:break
 qa_summary=folder/'qa/summary.json'
 qa_status=json.loads(qa_summary.read_text()).get('status','UNKNOWN') if qa_summary.exists() else 'NOT_AVAILABLE'
 receipt={'software_qa_status':qa_status,'candidate_build':6,'source_commit':delivery.get('candidate_source_commit'),'stages':records,'software_commands_exit_zero':len(records)==2 and all(r['returncode']==0 for r in records),'full_client_acceptance':False,'native_inference_and_human_checks':'See the release readiness report and retained run receipts.','trained_model_inference_started':False,'delivery_receipt_sha256':hashlib.sha256((ROOT/'WINDOWS_DELIVERY.json').read_bytes()).hexdigest()}
 (folder/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2));print('Evidence folder: '+str(folder))
 return 0 if receipt['software_commands_exit_zero'] else 1
if __name__=='__main__':
 try:raise SystemExit(main())
 except (OSError,ValueError,KeyError,TypeError) as exc:
  print('Verification stopped: '+str(exc),file=sys.stderr);raise SystemExit(2)
