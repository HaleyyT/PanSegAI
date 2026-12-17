import os
"""Client Studio command/status regressions; synthetic boundaries, no model run."""
from pathlib import Path
import io,json,sys
from types import SimpleNamespace
import pytest

SCRIPTS=Path(__file__).resolve().parents[2]/'scripts/client_demo'
sys.path.insert(0,str(SCRIPTS))
import client_console as app
from pansegai.cli import progress


class FakeSession:
    instances=[]
    code=2
    def __init__(self,root):
        self.root=root;self.folder=root/'logs';self.folder.mkdir(exist_ok=True)
        self.cli=root/'.venv-client/Scripts/pansegai.exe';self.events=[];self.calls=[]
        self.instances.append(self)
    def event(self,kind,**data):self.events.append((kind,data))
    def run(self,label,argv,**kwargs):self.calls.append((argv,kwargs));return self.code,''
    def support(self):pass


def studio(tmp_path):
    from pansegai.cli.studio import console_for
    return app.Studio(tmp_path,FakeSession,console_for(file=io.StringIO(),no_color=True))


def test_windows_command_parsing_preserves_copied_paths():
    tokens=app.parse_line('pansegai "C:\\scan folder\\α & $(literal).nii.gz" --out "results\\case 01"')
    assert tokens==['pansegai',r'C:\scan folder\α & $(literal).nii.gz','--out',r'results\case 01']
    with pytest.raises(ValueError,match='one line'):app.parse_line('pansegai a.nii\nwhoami')


def test_coverage_opens_newest_report_after_separate_windows_verifier(tmp_path,monkeypatch):
    old=tmp_path/'client-logs/build6-verification-old/qa/coverage/index.html'
    new=tmp_path/'client-logs/20261103T230000-new-test/qa/coverage/index.html'
    for path in [old,new]:
        path.parent.mkdir(parents=True);path.write_text('fixture coverage')
    os.utime(old,ns=(1000000000,1000000000))
    os.utime(new,ns=(2000000000,2000000000))
    selected=[];client=studio(tmp_path)
    monkeypatch.setattr(client,'opened',selected.append)
    assert client.execute(['coverage']) is True
    assert selected==[new]


def test_unknown_shell_command_is_not_executed(tmp_path):
    s=studio(tmp_path)
    with pytest.raises(ValueError,match='not executed'):s.execute(['powershell','Get-Process'])
    assert FakeSession.instances[-1].calls==[]


def test_inference_delegates_unchanged_args_and_logs_refusal(tmp_path,monkeypatch):
    monkeypatch.setattr(app,'adapter_snapshot',lambda:{'confirmed_disconnected':True})
    s=studio(tmp_path);tokens=['pansegai','examples/mri/scan.nii.gz','--out','results/mri-01']
    assert s.execute(tokens)
    session=FakeSession.instances[-1]
    assert session.calls[0][0]==[session.cli,*tokens[1:]]
    assert session.calls[0][1]['extra_env']['PANSEGAI_PROGRESS_FILE']==str(session.folder/'progress.jsonl')
    result=dict(session.events)['studio-result']
    assert result['exit_code']==2 and not result['fresh_verified_success']
    assert s.last_output is None


def test_previous_saved_receipt_cannot_become_fresh_success(tmp_path,monkeypatch):
    monkeypatch.setattr(app,'adapter_snapshot',lambda:{'confirmed_disconnected':True})
    monkeypatch.setattr(FakeSession,'code',0)
    old=tmp_path/'old';old.mkdir();(old/'run-receipt.json').write_text('{"status":"SUCCESS"}')
    s=studio(tmp_path)
    monkeypatch.setattr(s,'opened',lambda path:pytest.fail('Old result opened as new'))
    s.execute(['pansegai','scan.nii','--out','old'])
    assert not dict(FakeSession.instances[-1].events)['studio-result']['fresh_verified_success']


def test_test_and_replay_stay_separate_from_inference(tmp_path):
    s=studio(tmp_path)
    s.execute(['test']);test=FakeSession.instances[-1]
    assert str(tmp_path/'run_tests.py') in list(map(str,test.calls[0][0]))
    assert '--mutations' in test.calls[0][0]
    assert not dict(test.events)['studio-result']['fresh_verified_success']
    s.execute(['replay']);replay=FakeSession.instances[-1]
    assert str(tmp_path/'scripts/client_demo/replay_validation.py') in list(map(str,replay.calls[0][0]))
    assert '--include-ct' not in replay.calls[0][0]


def test_live_status_only_completes_on_actual_events(tmp_path,monkeypatch):
    path=tmp_path/'progress.jsonl';display=app.RunDisplay(path)
    assert display.state()=={}
    monkeypatch.setenv('PANSEGAI_PROGRESS_FILE',str(path))
    progress.emit(1,'start');progress.emit(1,'complete');progress.emit(2,'start')
    assert display.state()=={1:'complete',2:'start'}
    display.code=2
    assert 3 not in display.state() and 4 not in display.state()
    assert 'RUN / LIVE STATUS' in str(display.__rich__().title)


def test_progress_failure_does_not_change_model_execution(tmp_path,monkeypatch):
    monkeypatch.setenv('PANSEGAI_PROGRESS_FILE',str(tmp_path/'absent/progress.jsonl'))
    progress.emit(2,'start')
    monkeypatch.delenv('PANSEGAI_PROGRESS_FILE')
    progress.emit(2,'complete')


def test_studio_help_and_loop_are_not_a_shell(tmp_path):
    s=studio(tmp_path);answers=iter(['help','exit'])
    s.console.input=lambda prompt:next(answers)
    assert s.loop()==0
    output=s.console.file.getvalue()
    assert 'TERMINAL STUDIO' in output and 'fold 0 / MRI T2 fold 1' in output
    assert 'Fresh inference' in output and 'saved masks' in output


def test_verified_success_uses_published_receipt_and_opens_only_new_report(tmp_path,monkeypatch):
    from pansegai.cli import client_studio
    monkeypatch.setattr(app,'adapter_snapshot',lambda:{'confirmed_disconnected':True})
    record={'status':'SUCCESS','case_id':'scan','elapsed_seconds':1.0,'checkpoint_sha256':'synthetic'}
    def finished(self,label,argv,**kwargs):
        destination=tmp_path/'new'
        (destination/'scan_report').mkdir(parents=True)
        (destination/'run-receipt.json').write_text(json.dumps(record))
        (destination/'scan_pancreas.json').write_text('{}')
        (destination/'scan_report/index.html').write_text('synthetic fixture, not a prediction')
        return 0,''
    monkeypatch.setattr(FakeSession,'run',finished)
    shown=[];opened=[]
    monkeypatch.setattr(client_studio,'show_result',lambda metadata,report,receipt:shown.append(receipt))
    s=studio(tmp_path);monkeypatch.setattr(s,'opened',opened.append)
    s.execute(['pansegai','scan.nii.gz','--out','new'])
    assert shown==[record] and s.last_output==tmp_path/'new'
    assert opened==[tmp_path/'new/scan_report/index.html']
    assert dict(FakeSession.instances[-1].events)['studio-result']['fresh_verified_success']


def test_setup_finishes_in_studio_without_opening_cmd(tmp_path,monkeypatch):
    import windows_client
    python=tmp_path/'.venv-client'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python');python.parent.mkdir(parents=True);python.touch()
    (tmp_path/'.pansegai-client.json').write_text('{"phase":"READY"}')
    monkeypatch.setattr(windows_client,'ROOT',tmp_path)
    monkeypatch.setattr(FakeSession,'code',0)
    monkeypatch.setattr(windows_client,'Session',lambda:FakeSession(tmp_path))
    calls=[]
    monkeypatch.setattr(windows_client.subprocess,'call',lambda argv,**kw:calls.append(argv) or 0)
    assert windows_client.setup()==0
    assert calls[0][0]==str(python)
    assert Path(calls[0][1]).name=='client_console.py'
    assert not any('cmd.exe' in str(arg).lower() or arg=='menu' for arg in calls[0])


def test_studio_main_refuses_different_installed_environment(tmp_path,monkeypatch,capsys):
    from pansegai.cli import local_setup
    monkeypatch.setattr(local_setup,'managed_routes',lambda:tmp_path/'routes.json')
    monkeypatch.setattr(app,'ROOT',tmp_path/'different-source')
    assert app.main()==2
    assert 'Use SETUP.cmd' in capsys.readouterr().err


@pytest.mark.parametrize('command',['cls','clear','CLS','CLEAR'])
def test_clear_preserves_result_and_evidence_without_starting_a_process(tmp_path,monkeypatch,command):
    s=studio(tmp_path)
    previous=tmp_path/'existing-result'
    s.last_output=previous
    evidence=tmp_path/'evidence.txt'
    evidence.write_text('preserve this evidence')
    before=len(FakeSession.instances)
    cleared=[]
    monkeypatch.setattr(s.console,'clear',lambda:cleared.append(True))
    assert s.execute([command]) is True
    assert cleared==[True]
    assert s.last_output==previous and evidence.read_text()=='preserve this evidence'
    assert len(FakeSession.instances)==before
    assert 'TERMINAL STUDIO' in s.console.file.getvalue()


def test_clear_does_not_accept_shell_arguments(tmp_path):
    s=studio(tmp_path)
    with pytest.raises(ValueError,match='not executed'):
        s.execute(['cls','&','whoami'])
