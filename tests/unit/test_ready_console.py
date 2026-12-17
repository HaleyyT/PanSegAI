"""Ready terminal delegates arguments and preserves honest inference evidence."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2]/'scripts/client_demo'
sys.path.insert(0, str(SCRIPTS))
import ready_console as ready


class FakeSession:
    instances = []
    code = 0
    def __init__(self, root):
        self.root = root
        self.cli = root/'.venv-client/Scripts/pansegai.exe'
        self.events = []
        self.commands = []
        self.instances.append(self)
    def event(self, kind, **data): self.events.append((kind, data))
    def run(self, label, args, **kwargs):
        self.commands.append((args, kwargs))
        return self.code, ''
    def support(self): pass


def test_ready_terminal_environment_is_local_and_clean(tmp_path, monkeypatch):
    monkeypatch.setenv('PYTHONPATH','stale')
    monkeypatch.setenv('PANSEGAI_OFFLINE','1')
    monkeypatch.setenv('PANSEGAI_ROUTES_CONFIG','stale')
    before = dict(os.environ)
    env = ready.child_environment(tmp_path)
    assert env['PATH'].split(os.pathsep)[:2] == [str(tmp_path/'windows-bin'), str(tmp_path/'.venv-client/Scripts')]
    assert all(k not in env for k in ('PYTHONPATH','PANSEGAI_OFFLINE','PANSEGAI_ROUTES_CONFIG'))
    assert dict(os.environ) == before


@pytest.mark.parametrize('code', [0,2,130])
def test_command_preserves_arguments_and_exit_without_guessing_pass(tmp_path, monkeypatch, code):
    monkeypatch.setattr(FakeSession,'code',code)
    tokens = ['scan with spaces & α.nii.gz', '--out', 'results/case 01']
    monkeypatch.setattr(ready,'adapter_snapshot',lambda:{'confirmed_disconnected':False})
    assert ready.run_command(tokens,tmp_path,FakeSession) == code
    session = FakeSession.instances[-1]
    assert session.commands == [([session.cli,*tokens], {'expected':None})]
    assert dict(session.events)['console-result']['exit_code'] == code
    assert dict(session.events)['console-result']['receipt'] is None


def test_existing_saved_report_is_not_opened_as_fresh_inference(tmp_path, monkeypatch):
    destination = tmp_path/'results/old'
    (destination/'scan_report').mkdir(parents=True)
    (destination/'run-receipt.json').write_text(json.dumps({'status':'SUCCESS'}))
    (destination/'scan_report/index.html').write_text('saved prediction')
    monkeypatch.setattr(FakeSession,'code',0)
    monkeypatch.setattr(ready,'adapter_snapshot',lambda:{'confirmed_disconnected':True})
    monkeypatch.setattr(ready.os,'startfile',lambda p:pytest.fail('Old report opened as fresh'),raising=False)
    ready.run_command(['scan.nii.gz','--out',str(destination)],tmp_path,FakeSession)
    assert dict(FakeSession.instances[-1].events)['console-result']['receipt'] is None


def test_ready_terminal_validates_binding_before_opening_cmd(tmp_path, monkeypatch):
    (tmp_path/'.pansegai-client.json').write_text('{"phase":"READY"}')
    calls = []
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ready.subprocess,'run',run)
    assert ready.open_ready(tmp_path) == 0
    assert 'managed_routes() is not None' in calls[0][0][-1]
    assert calls[1][0][-2:] == ['/D','/K']
    assert calls[1][1]['cwd'] == tmp_path
    assert 'shell' not in calls[1][1]


def test_native_cmd_shim_preserves_quoted_paths_and_nonzero_exit(tmp_path):
    if os.name != 'nt':
        pytest.skip('Native Windows CMD quoting')
    # Exercise the actual batch shim with a stdlib-only throwaway venv; this is
    # an argument/exit-code check, not a PanSegAI installation or model test.
    import venv
    root = tmp_path/'client space'
    venv.EnvBuilder(with_pip=False).create(root/'.venv-client')
    (root/'windows-bin').mkdir()
    (root/'scripts/client_demo').mkdir(parents=True)
    (root/'windows-bin/pansegai.cmd').write_bytes((SCRIPTS.parents[1]/'windows-bin/pansegai.cmd').read_bytes())
    (root/'scripts/client_demo/ready_console.py').write_text(
        "import json,sys\nfrom pathlib import Path\nPath(__file__).parents[2].joinpath('argv.json').write_text(json.dumps(sys.argv[1:]))\nraise SystemExit(23)\n")
    command = '"' + str(root/'windows-bin/pansegai.cmd') + '" "scan & α.nii.gz" --out "results/case 01"'
    result = subprocess.run(f'"{os.environ["COMSPEC"]}" /D /S /C "{command}"',capture_output=True,text=True)
    assert result.returncode == 23, (result.stdout,result.stderr)
    assert json.loads((root/'argv.json').read_text()) == ['command','scan & α.nii.gz','--out','results/case 01']
