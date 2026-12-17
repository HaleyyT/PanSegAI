"""Handover automation must retain failures, privacy and human acceptance boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest
from scripts.client_demo import acceptance as check
from pansegai.cli import local_setup


@pytest.fixture
def rehearsal(tmp_path,monkeypatch):
    root=tmp_path/'Software with spaces';root.mkdir()
    assets=root/'assets/model';assets.mkdir(parents=True)
    monkeypatch.setattr(check,'ROOT',root)
    monkeypatch.setattr(local_setup,'managed_routes',lambda:(assets/'handover/routes.json').resolve())
    calls=[]
    def execute(name,command,output,env,timeout,expected=0):
        calls.append((name,list(command),dict(env)))
        (output/(name+'.log')).write_text('error: Modality is uncertain' if name=='reject-unknown' else 'synthetic stage')
        if name=='qa':
            (output/'qa').mkdir();(output/'qa/summary.json').write_text(json.dumps({'status':'PARTIAL','tests':{'skipped':4}}))
        if name=='validation-row':
            (output/'validation-row').mkdir()
            (output/'validation-row/reproduced_row.json').write_text(json.dumps({
                'role':'DEVELOPMENT_VALIDATION_NOT_LOCKED_OR_EXTERNAL','n':100,
                'mean_dice':.8,'median_dice':.8,'iqr':.1,'worst_dice':.5}))
        if name.endswith('-inference'):
            destination=Path(command[-1]);destination.mkdir()
            (destination/'run-receipt.json').write_text('{"status":"SUCCESS"}')
            (destination/'run_registry.csv').write_text('synthetic fixture')
        return {'name':name,'status':'PASS','exit_code':expected,'expected_exit_code':expected,'seconds':.1,'log':name+'.log'}
    monkeypatch.setattr(check,'execute',execute)
    return root,assets,calls


@pytest.mark.parametrize('flags',[[],['--checks-only'],['--include-ct'],['--docker']])
def test_one_command_runs_only_declared_scope_and_never_certifies_client(rehearsal,flags):
    root,assets,calls=rehearsal;out=root/'evidence'
    assert check.main(['--assets-dir',str(assets),'--out',str(out),*flags])==0
    record=json.loads((out/'summary.json').read_text())
    names=[n for n,_,_ in calls]
    assert record['status']=='TECHNICAL_SCOPE_PASSED_CLIENT_DOD_PARTIAL'
    assert record['full_client_acceptance'] is False
    assert names[:3]==['qa','validation-row','reject-unknown']
    assert ('MRI_T2-inference' in names)==('--checks-only' not in flags)
    assert ('CT-inference' in names)==('--include-ct' in flags)
    assert ('--docker' in calls[0][1])==('--docker' in flags)
    for name,command,env in calls:
        assert not any(x in env for x in ['PYTHONPATH','PANSEGAI_ROUTES_CONFIG','PANSEGAI_OFFLINE'])
        if name.endswith('-inference'):
            assert len(command)==4 and str(command[1]).endswith('scan.nii.gz') and command[2]=='--out'
    assert (out/'SUMMARY.html').is_file() and record['pending_human_or_external_gates']
    with zipfile.ZipFile(out/'shareable-evidence.zip') as archive:
        assert 'SUMMARY.html' in archive.namelist() and archive.testzip() is None


@pytest.mark.parametrize('failure',['qa','rejection','verification','cancel','missing-records'])
def test_failed_or_cancelled_check_cannot_become_acceptance_pass(rehearsal,monkeypatch,failure):
    root,assets,calls=rehearsal;original=check.execute
    def execute(name,*args,**kwargs):
        if failure=='cancel' and name=='qa':raise KeyboardInterrupt
        if failure=='verification' and name=='qa':raise ValueError('fixture verification failure')
        result=original(name,*args,**kwargs)
        if (failure=='qa' and name=='qa') or (failure=='rejection' and name=='reject-unknown'):
            result['status']='FAIL'
        if failure=='missing-records' and name.endswith('-inference'):
            (Path(args[0][-1])/'run_registry.csv').unlink()
        return result
    monkeypatch.setattr(check,'execute',execute)
    out=root/'failed'
    assert check.main(['--assets-dir',str(assets),'--out',str(out)])==(130 if failure=='cancel' else 1)
    assert json.loads((out/'summary.json').read_text())['status']=='FAIL'
    if failure in {'qa','rejection'}:assert not any(n.endswith('-inference') for n,_,_ in calls)


def test_unexpected_rejection_output_stops_real_inference(rehearsal,monkeypatch):
    root,assets,calls=rehearsal;original=check.execute
    def execute(name,command,output,*a,**kw):
        result=original(name,command,output,*a,**kw)
        if name=='reject-unknown':(output/'rejected-unknown').mkdir()
        return result
    monkeypatch.setattr(check,'execute',execute)
    assert check.main(['--assets-dir',str(assets),'--out',str(root/'bad-rejection')])==1
    assert not any(n.endswith('-inference') for n,_,_ in calls)


@pytest.mark.parametrize('flags',[['--timeout','0'],['--checks-only','--include-ct']])
def test_invalid_arguments_fail_before_actions(rehearsal,flags):
    root,assets,calls=rehearsal
    with pytest.raises(SystemExit) as exc:check.main(['--assets-dir',str(assets),*flags])
    assert exc.value.code==2 and not calls


def test_wrong_bundle_and_immutable_output_paths_refuse(rehearsal,monkeypatch):
    root,assets,calls=rehearsal
    for out in [root,assets/'report']:
        with pytest.raises(SystemExit) as exc:check.main(['--assets-dir',str(assets),'--out',str(out)])
        assert exc.value.code==2
    monkeypatch.setattr(local_setup,'managed_routes',lambda:root/'wrong')
    with pytest.raises(SystemExit) as exc:check.main(['--assets-dir',str(assets)])
    assert exc.value.code==2 and not calls


def test_evidence_archive_excludes_private_pixels_models_and_viewers(tmp_path):
    for name in ['scan.nii.gz','model.pth','overlay.png','index.html','unlisted.json']:(tmp_path/name).write_bytes(b'private fixture')
    (tmp_path/'qa/coverage').mkdir(parents=True)
    (tmp_path/'qa/coverage/index.html').write_text('synthetic source coverage')
    (tmp_path/'qa/coverage/accidental-model.pth').write_bytes(b'must not be archived')
    (tmp_path/'qa/pytest.log').write_text('synthetic test log')
    (tmp_path/'run-receipt.json').write_text('{}')
    (tmp_path/'scan_report').mkdir();(tmp_path/'scan_report/summary.json').write_text('private embedded viewer')
    with zipfile.ZipFile(check.evidence_archive(tmp_path)) as archive:
        assert set(archive.namelist())=={'qa/coverage/index.html','qa/pytest.log','run-receipt.json'}


def test_real_stage_exit_and_missing_program_are_not_guessed(tmp_path,monkeypatch):
    monkeypatch.setattr(check,'ROOT',tmp_path)
    result=check.execute('reject',[sys.executable,'-c','raise SystemExit(2)'],tmp_path,os.environ.copy(),10,expected=2)
    assert result['status']=='PASS' and result['exit_code']==2
    result=check.execute('missing',[str(tmp_path/'missing-executable')],tmp_path,os.environ.copy(),10)
    assert result['status']=='FAIL' and result['exit_code']==127


def test_timeout_stops_only_owned_process_and_records_failure(tmp_path,monkeypatch):
    monkeypatch.setattr(check,'ROOT',tmp_path);stopped=[]
    process=SimpleNamespace(pid=1234,wait=lambda **kw:(_ for _ in ()).throw(subprocess.TimeoutExpired('fixture',1)))
    monkeypatch.setattr(check.subprocess,'Popen',lambda *a,**kw:process)
    monkeypatch.setattr(check,'stop_process',lambda p:stopped.append(p))
    result=check.execute('timeout',['fixture'],tmp_path,{},1)
    assert result['status']=='FAIL' and result['exit_code']==124 and stopped==[process]


@pytest.mark.skipif(os.name!='posix',reason='POSIX process-group semantics; actual Windows cleanup needs Windows acceptance')
def test_owned_posix_group_cleanup_is_bounded(monkeypatch):
    calls=[]
    monkeypatch.setattr(check.os,'killpg',lambda pid,sig:calls.append((pid,sig)))
    process=SimpleNamespace(pid=4321,wait=lambda **kw:None)
    check.stop_process(process)
    assert calls==[(4321,check.signal.SIGTERM),(4321,check.signal.SIGKILL)]


def test_stage_cancellation_cleans_owned_child_then_propagates(tmp_path,monkeypatch):
    monkeypatch.setattr(check,'ROOT',tmp_path);stopped=[]
    process=SimpleNamespace(pid=2345,wait=lambda **kw:(_ for _ in ()).throw(KeyboardInterrupt()))
    monkeypatch.setattr(check.subprocess,'Popen',lambda *a,**kw:process)
    monkeypatch.setattr(check,'stop_process',lambda p:stopped.append(p))
    with pytest.raises(KeyboardInterrupt):check.execute('cancel',['fixture'],tmp_path,{},10)
    assert stopped==[process] and (tmp_path/'cancel.log').exists()


@pytest.mark.parametrize('after_kill',[0,None])
def test_windows_cleanup_targets_only_owned_pid_without_shell(monkeypatch,after_kill):
    calls=[];polls=iter([None,after_kill]);killed=[]
    process=SimpleNamespace(pid=3456,poll=lambda:next(polls),kill=lambda:killed.append(True),wait=lambda:None)
    monkeypatch.setattr(check,'os',SimpleNamespace(name='nt',environ={'SystemRoot':'C:/Windows'}))
    monkeypatch.setattr(check.subprocess,'run',lambda command,**kw:calls.append((command,kw)))
    check.stop_process(process)
    command,kw=calls[0]
    assert command[1:]==['/PID','3456','/T','/F'] and 'shell' not in kw and kw['check'] is False
    assert bool(killed)==(after_kill is None)


def test_completed_windows_process_is_not_killed(monkeypatch):
    monkeypatch.setattr(check,'os',SimpleNamespace(name='nt'))
    process=SimpleNamespace(poll=lambda:0,wait=lambda:None)
    monkeypatch.setattr(check.subprocess,'run',lambda *a,**kw:pytest.fail('Completed process must not be killed'))
    check.stop_process(process)


@pytest.mark.skipif(os.name!='posix',reason='POSIX process-group exception simulation')
def test_posix_cleanup_handles_exited_group_and_unresponsive_parent(monkeypatch):
    calls=[]
    def gone(pid,sig):calls.append((pid,sig));raise ProcessLookupError
    monkeypatch.setattr(check.os,'killpg',gone)
    def wait(**kwargs):
        if kwargs:raise subprocess.TimeoutExpired('fixture',3)
    check.stop_process(SimpleNamespace(pid=4567,wait=wait))
    assert calls==[(4567,check.signal.SIGTERM),(4567,check.signal.SIGKILL)]


def test_existing_report_directory_is_preserved(rehearsal):
    root,assets,calls=rehearsal
    out=root/'existing';out.mkdir();(out/'keep').write_text('previous evidence')
    with pytest.raises(SystemExit) as exc:check.main(['--assets-dir',str(assets),'--out',str(out)])
    assert exc.value.code==2 and not calls and (out/'keep').read_text()=='previous evidence'
