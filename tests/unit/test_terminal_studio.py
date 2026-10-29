from pathlib import Path
from types import SimpleNamespace
import pytest
from pansegai.cli.main import main
from pansegai.cli import studio


def test_quoted_file_paths():
    assert studio.clean_path('"/tmp/a scan.nii.gz"') == Path('/tmp/a scan.nii.gz')
    assert studio.clean_path("'/tmp/a scan.nii'") == Path('/tmp/a scan.nii')


def test_studio_requires_interactive_not_json(capsys):
    assert main(['studio','--json'])==2
    assert 'not both' in capsys.readouterr().err


def test_bundled_wizard_keeps_verified_identity_and_device_choice(tmp_path,monkeypatch):
    import torch
    from prompt_toolkit.application.current import create_app_session
    from prompt_toolkit.input import DummyInput
    from prompt_toolkit.output import DummyOutput
    image=tmp_path/'demo/image/pancreas_004.nii.gz'; image.parent.mkdir(parents=True);image.touch()
    ref=tmp_path/'demo/reference/pancreas_004.nii.gz'; ref.parent.mkdir(parents=True);ref.touch()
    args=SimpleNamespace(config=tmp_path/'pansegai.json',input=None,reference=None,case_id=None,
                         mode='general',device='cpu',tta='off',output_dir=None,no_color=True)
    answers=iter(['demo','bundled','auto','on',str(tmp_path/'new-output'),True])
    monkeypatch.setattr(studio,'_answer',lambda q:next(answers))
    monkeypatch.setattr(studio.sys.stdin,'isatty',lambda:True)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    # The answers are mocked; do not require a real Win32 console to construct
    # questionary's prompts inside this noninteractive regression test.
    with create_app_session(input=DummyInput(), output=DummyOutput()):
        studio.interactive(args)
    assert args.input==image and args.reference==ref
    assert args.mode=='verified' and args.case_id=='pancreas_004'
    assert args.device=='auto' and args.tta=='on'
    assert not args.output_dir.exists()


def test_failed_stage_is_not_reported_as_completed(capsys):
    terminal=studio.Terminal(no_color=True)
    with pytest.raises(ValueError):
        with terminal.stage(2,'Inference'):
            raise ValueError('failure')
    text=capsys.readouterr().err
    assert 'stopped' in text and '✓' not in text


@pytest.mark.parametrize('width',[44,90])
def test_tty_result_panel_renders_at_terminal_widths(width):
    from io import StringIO
    stream=StringIO()
    console=studio.console_for(file=stream,force_terminal=True,width=width)
    console.print(studio.banner())
    console.print(studio.result_panel({'case_id':'scan','device':'cpu','tta':'off','runtime_seconds':1,
        'result_kind':'saved','upload_context':{'training_exposure':'UNKNOWN'},'metrics':{},'output_dir':'results/run'}))
    assert 'SAVED RESULT' in stream.getvalue()
    assert 'Not evaluated' in stream.getvalue()
