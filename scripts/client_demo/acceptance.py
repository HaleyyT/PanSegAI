"""One local handover rehearsal: QA, saved-row reproduction and explicit DoD gaps.

No training, new downloads, new held-out cohort inference, hardware changes or
automatic client approval. Default real inference is the previously rehearsed MRI
case; CT is opt-in because its CPU runtime can exceed the demo window.
"""
import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def stop_process(process):
    """Stop only the owned child's process tree; no global process matching."""
    if os.name == 'posix':
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        killer = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/taskkill.exe'
        subprocess.run([str(killer), '/PID', str(process.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if process.poll() is None:
            process.kill()
    process.wait()


def execute(name, command, output, env, timeout, expected=0):
    log = output / (name + '.log')
    start = time.monotonic()
    print(f'{name}: running; log {log}', flush=True)
    with log.open('x', encoding='utf-8') as stream:
        try:
            process = subprocess.Popen([str(a) for a in command], cwd=ROOT, env=env,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=os.name == 'posix',
                creationflags=getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) if os.name == 'nt' else 0)
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                stop_process(process); code = 124
                stream.write('\nTimed out; owned process-tree cleanup requested.\n')
            except KeyboardInterrupt:
                stop_process(process)
                raise
        except OSError as exc:
            stream.write(str(exc) + '\n'); code = 127
    return {'name':name, 'status':'PASS' if code == expected else 'FAIL',
            'exit_code':code, 'expected_exit_code':expected,
            'seconds':round(time.monotonic()-start,3), 'log':log.name,
            'command':[str(a) for a in command]}


def evidence_archive(output):
    """Explicit allowlist: no scans, masks, PNGs, model bytes or embedded viewers."""
    names = {'summary.json','SUMMARY.md','SUMMARY.html','reproduced_row.json','saved-run.json',
             'single-case-score.json','run-receipt.json','run_registry.csv','coverage.json','coverage.xml','pytest.xml'}
    archive = output / 'shareable-evidence.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob('*')):
            relative = path.relative_to(output)
            if not path.is_file() or path.is_symlink() or 'scan_report' in relative.parts:
                continue
            if path.name.lower().endswith(('.nii','.nii.gz','.dcm','.dicom','.pth','.pt','.ckpt','.onnx','.whl')):
                continue
            coverage = relative.parts[:2] == ('qa','coverage')
            logs = path.suffix == '.log' and (len(relative.parts) == 1 or relative.parts[0] == 'qa')
            if path.name in names or coverage or logs:
                bundle.write(path, relative.as_posix())
    return archive


def report(output, stages, *, include_ct, checks_only):
    failed = any(s['status']=='FAIL' for s in stages)
    actual_windows = sys.platform == 'win32'
    pending = [
        'Client observes/signs off the actual recipient machine, overlays, orientation, failures and timing.',
        'Physically disconnect Wi-Fi/Ethernet and record the observed offline run; software cannot certify the switch was off.',
        'Confirm training/validation exclusions and any patient/pretraining overlap; demo cases are already rehearsed.',
        'Final single-checkpoint held-out/external results table, matched baselines/targets, summaries and paired uncertainty.',
        'Final presentation/user-story status, labelled CT recording fallback if needed, and Outlook/Zoom invitation.',
        'University Actions/required review/main merge/final publication remain separate release gates.'
    ]
    if not actual_windows:
        pending.insert(0,'Repeat this exact package on Windows x64/Python 3.11; Mac/Linux results do not certify Windows.')
    if checks_only:
        pending.insert(0,'Fresh delivered-model inference was deliberately not requested (--checks-only).')
    if not include_ct:
        pending.insert(0,'Fresh CT CPU inference not requested; use --include-ct for the longer full-modality rehearsal.')
    if any(s.get('qa_tests',{}).get('skipped',0) for s in stages):
        pending.insert(0,'Explicit software-QA skips remain unverified; consult qa/summary.json and JUnit, not only the exit code.')
    summary = {'schema_version':1,'status':'FAIL' if failed else 'TECHNICAL_SCOPE_PASSED_CLIENT_DOD_PARTIAL',
        'utc':datetime.now(timezone.utc).isoformat(), 'platform':platform.platform(),
        'machine':platform.machine(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),
        'python':sys.version,'windows_execution_observed':actual_windows,
        'checks_only':checks_only,'ct_requested':include_ct,'full_client_acceptance':False,
        'source_release':json.loads((ROOT/'SOFTWARE_RELEASE.json').read_text()) if (ROOT/'SOFTWARE_RELEASE.json').is_file() else {'source':'checkout; record Git commit separately'},
        'stages':stages,'pending_human_or_external_gates':pending,
        'scope':'Local software/model handover rehearsal only. No new cohort evaluation, model selection or clinical approval.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    lines = ['# PanSegAI handover check', '', summary['status'], '',
             *[f'- {s["name"]}: {s["status"]}' for s in stages], '', '## Still pending', '',
             *['- [ ] '+p for p in pending], '',
             'Open qa/coverage/index.html for coverage. Local inference folders contain private pixels; share only the allowlisted evidence ZIP after checking its audience.']
    (output/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    rows = ''.join('<tr><td>'+html.escape(s['name'])+'</td><td>'+html.escape(s['status'])+'</td><td>'+html.escape(json.dumps(s['row']) if 'row' in s else s.get('note',''))+'</td></tr>' for s in stages)
    items = ''.join('<li>'+html.escape(p)+'</li>' for p in pending)
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><title>PanSegAI handover check</title><style>body{font:17px system-ui;max-width:900px;margin:40px auto;padding:0 20px;line-height:1.5}td{padding:5px 20px 5px 0}li{margin:10px 0}</style><h1>PanSegAI handover check</h1><p>'+html.escape(summary['status'])+'</p><p>'+html.escape(summary['platform'])+'</p><table>'+rows+'</table><p><a href="qa/coverage/index.html">Open coverage report</a></p><h2>Still pending</h2><ul>'+items+'</ul><p>No automatic client or clinical approval. Model/scientific recipes were not changed.</p></html>'
    (output/'SUMMARY.html').write_text(page,encoding='utf-8')
    evidence_archive(output)
    print(summary['status'] + '\nOpen: ' + (output/'SUMMARY.html').as_uri(),flush=True)
    print('Evidence without pixel/model files: '+str(output/'shareable-evidence.zip'),flush=True)
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--docker',action='store_true')
    parser.add_argument('--include-ct',action='store_true',help='Also run CT; earlier Mac CPU execution took about 77 minutes.')
    parser.add_argument('--checks-only',action='store_true',help='Prepare/check without new inference; never a complete inference acceptance pass.')
    parser.add_argument('--timeout',type=int,default=7200,help='Maximum seconds per stage; owned child cleanup requested on timeout.')
    args = parser.parse_args(argv)
    if args.timeout <= 0 or (args.checks_only and args.include_ct):
        parser.error('Timeout must be positive; --checks-only cannot be combined with --include-ct.')
    from pansegai.cli.local_setup import managed_routes
    assets = args.assets_dir.expanduser().resolve()
    if managed_routes() != (assets/'handover/routes.json').resolve():
        parser.error('Use the setup-owned runtime and matching saved bundle; no alternate model paths.')
    output = (args.out or ROOT/'handover-checks'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')).expanduser().resolve()
    if output.is_relative_to(assets) or output == ROOT:
        parser.error('Reports must not replace the software root or live inside immutable model assets.')
    try:
        output.mkdir(parents=True,exist_ok=False)
    except FileExistsError:
        parser.error('Choose a new report folder; earlier evidence is never overwritten.')
    env = os.environ.copy()
    for key in ['PYTHONPATH','PANSEGAI_ROUTES_CONFIG','PANSEGAI_OFFLINE','PANSEGAI_OFFLINE_GUARD_ACTIVE','PYTHONOPTIMIZE']:
        env.pop(key,None)
    env.update(CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg',MPLCONFIGDIR=str(ROOT/'.cache/matplotlib'),
               PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    cli = Path(sys.executable).parent / ('pansegai.exe' if os.name == 'nt' else 'pansegai')
    stages = []
    def run(name, command, expected=0):
        result = execute(name,command,output,env,args.timeout,expected)
        stages.append(result)
        return result['status']=='PASS'
    try:
        if not run('qa',[sys.executable,ROOT/'run_tests.py','--assets-dir',assets,'--mutations','--out',output/'qa',*(['--docker'] if args.docker else [])]):
            return report(output,stages,include_ct=args.include_ct,checks_only=args.checks_only)
        qa = json.loads((output/'qa/summary.json').read_text())
        stages[-1]['qa_scope_status'] = qa['status']
        stages[-1]['qa_tests'] = qa['tests']
        if qa['tests']['skipped']:
            stages[-1]['note'] = 'Explicit skips remain unverified; this is not full client acceptance.'
        if run('validation-row',[sys.executable,ROOT/'scripts/client_demo/replay_validation.py','--handover',assets/'handover','--out',output/'validation-row']):
            row = json.loads((output/'validation-row/reproduced_row.json').read_text(encoding='utf-8'))
            stages[-1]['row'] = {key:row[key] for key in ['role','n','mean_dice','median_dice','iqr','worst_dice']}
            print('Reproduced saved validation row: '+json.dumps(stages[-1]['row']),flush=True)
        image = assets/'demo_mri_replay/scan.nii.gz'
        rejected = output/'rejected-unknown'
        run('reject-unknown',[cli,image,'--out',rejected,'--input-metadata',output/'missing-acquisition.json'],expected=2)
        if rejected.exists() or 'Modality is uncertain' not in (output/'reject-unknown.log').read_text():
            stages[-1]['status']='FAIL'
            stages[-1]['reason']='Rejection did not prove uncertainty with no output folder.'
        if stages[-1]['status'] != 'PASS':
            return report(output,stages,include_ct=args.include_ct,checks_only=args.checks_only)
        print('Expected rejection (exit 2): '+(output/'reject-unknown.log').read_text().strip(),flush=True)
        if not args.checks_only:
            print('Fresh MRI CPU inference on a previously rehearsed case follows; this is not unseen-case efficacy.',flush=True)
            for modality, folder in [('MRI_T2','demo_mri_replay'), *([('CT','handover/validation/ct')] if args.include_ct else [])]:
                case = assets/folder
                destination = output/('mri' if modality=='MRI_T2' else 'ct')
                if not run(modality+'-inference',[cli,case/'scan.nii.gz','--out',destination]):
                    continue
                run(modality+'-saved-run',[cli,'verify-run','--metadata',destination/'scan_pancreas.json','--output',destination/'saved-run.json'])
                run(modality+'-score',[cli,'evaluate-case','--prediction',destination/'scan_pancreas.nii.gz',
                    '--reference',case/'reference.nii.gz','--target','mri_pancreas' if modality=='MRI_T2' else 'ct_union',
                    '--output',destination/'single-case-score.json'])
                record = json.loads((destination/'run-receipt.json').read_text())
                if record['status']!='SUCCESS' or not (destination/'run_registry.csv').is_file():
                    stages.append({'name':modality+'-records','status':'FAIL','reason':'Successful verified run records missing.'})
    except KeyboardInterrupt:
        stages.append({'name':'operator-cancellation','status':'FAIL','reason':'Cancelled; partial evidence retained.'})
        report(output,stages,include_ct=args.include_ct,checks_only=args.checks_only)
        return 130
    except (OSError,ValueError,KeyError,TypeError) as exc:
        stages.append({'name':'verification','status':'FAIL','reason':str(exc)})
    return report(output,stages,include_ct=args.include_ct,checks_only=args.checks_only)


if __name__=='__main__':
    raise SystemExit(main())
