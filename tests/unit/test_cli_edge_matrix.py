"""Scripted CLI edge cases without external inference, sockets or browser UI."""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from test_client_cli import bundle, flags
from pansegai.cli import demo, studio
cli=importlib.import_module('pansegai.cli.main')


def test_visualization_interaction_reprompts_and_eof(monkeypatch,tmp_path,capsys):
    values=iter(['','bad','-1','999','mask','coronal','scan','1','q'])
    monkeypatch.setattr('builtins.input',lambda p:next(values))
    renders=[];monkeypatch.setattr(cli,'_render_and_save',lambda *args:renders.append(args))
    assert cli._run_interactive(np.zeros((3,4,5)),None,'axial',0,'scan',tmp_path/'view.png')==0
    assert renders[-1][2:5]==('coronal',1,'scan')
    text=capsys.readouterr().out
    assert 'needs a mask' in text and 'Slice must' in text
    monkeypatch.setattr('builtins.input',lambda p:(_ for _ in ()).throw(EOFError()))
    monkeypatch.setattr(cli,'_render_and_save',lambda *a:(_ for _ in ()).throw(ValueError('render failed')))
    assert cli._run_interactive(np.zeros((3,4,5)),None,'axial',0,'scan',tmp_path/'view.png')==0
    assert 'render failed' in capsys.readouterr().out


@pytest.mark.parametrize('command',['serve-fold2','serve-mri-review','serve'])
def test_servers_construct_app_without_opening_sockets(monkeypatch,tmp_path,command):
    import uvicorn
    from pansegai.web import app,routing
    sentinel=object();calls=[]
    monkeypatch.setattr(app,'create_fold2_app',lambda **kw:sentinel)
    monkeypatch.setattr(routing,'create_routed_app',lambda *a,**kw:sentinel)
    monkeypatch.setattr(uvicorn,'run',lambda application,**kw:calls.append((application,kw)))
    args=[command,'--output-root',str(tmp_path/'out')]
    if command=='serve':args+=['--config',str(tmp_path/'routes.json')]
    else:args+=['--model-bundle',str(tmp_path/'bundle'),'--protocol-manifest',str(tmp_path/'manifest.csv'),'--device','cpu']
    assert cli.main(args)==0
    assert calls[0][0] is sentinel and calls[0][1]['host']=='127.0.0.1'
    if command=='serve':
        monkeypatch.setattr(routing,'create_routed_app',lambda *a,**kw:(_ for _ in ()).throw(ValueError('bad routes')))
        assert cli.main(args)==2


@pytest.mark.parametrize('options', [
    ['--model','nnunet','--backend','totalsegmentator'],
    ['--enable-tta'], ['--model','nnunet','--fast'], ['--disable-tta'],
    ['--mri-review'], ['--inference-strategy','ensemble'],
    ['--reference','reference.nii.gz'], ['--mri-release-policy','policy'],
    ['--model','nnunet'], ['--model','nnunet','--modality','MRI_T2','--mri-review'],
    ['--model','nnunet','--modality','MRI_T2','--mri-release-policy','policy'],
])
def test_conflicting_inference_options_fail_before_model(tmp_path,options,capsys):
    assert cli.main(['infer','--input',str(tmp_path/'image.nii.gz'),'--output',str(tmp_path/'out.nii.gz'),*options])==2
    assert 'error:' in capsys.readouterr().err and not (tmp_path/'out.nii.gz').exists()


def test_fold2_validation_forwards_bound_identity(monkeypatch,tmp_path):
    calls=[]
    monkeypatch.setattr(cli,'validate_fold2_demo_request',lambda **kw:calls.append(kw) or SimpleNamespace(contract={'fold':2},manifest_row={'case_id':'CASE'}))
    args=SimpleNamespace(model_bundle=tmp_path,demo_case_id='CASE',protocol_manifest=tmp_path/'m.csv',input=tmp_path/'scan.nii.gz')
    assert cli._validate_fold2_demo_input(args)==({'fold':2},{'case_id':'CASE'})
    assert calls[0]['case_id']=='CASE'


@pytest.mark.parametrize('json_output',[False,True])
def test_doctor_checks_environment_without_inference(bundle,tmp_path,monkeypatch,json_output,capsys):
    monkeypatch.setattr(demo.shutil,'which',lambda name:'synthetic-predictor')
    monkeypatch.setattr(demo,'version',lambda name:'synthetic-version')
    args=['doctor','--model-bundle',str(bundle[0]),'--protocol-manifest',str(bundle[1]),'--device','cpu']
    assert cli.main(args+(['--json'] if json_output else []))==0
    text=capsys.readouterr().out
    assert 'ready' in text and 'Readiness check only' in text
    monkeypatch.setattr(demo.shutil,'which',lambda name:None)
    monkeypatch.setattr(demo.sys,'executable',str(tmp_path/'missing/python'))
    assert cli.main(args)==2


def test_invalid_config_and_wrong_manifest_are_clear(bundle,tmp_path):
    path=tmp_path/'config.json';path.write_text('[]')
    args=cli.build_parser().parse_args(['doctor','--config',str(path)])
    with pytest.raises(ValueError,match='version-1'):demo.model_paths(args)
    bundle[5]['frozen_manifest_sha256']='wrong'
    with pytest.raises(ValueError,match='SHA-256'):demo.check_model(bundle[0],bundle[1])
    with pytest.raises(ValueError):demo.demo(cli.build_parser().parse_args(['demo']))


def test_verified_demo_binds_reference_and_exposure(bundle,tmp_path,monkeypatch):
    seen=[]
    monkeypatch.setattr(demo,'validate_fold2_demo_request',lambda **kw:SimpleNamespace(manifest_row={'case_id':'scan'}))
    monkeypatch.setattr(demo,'validate_fold2_demo_reference',lambda p,r:seen.append((p,r)))
    out=tmp_path/'verified'
    assert cli.main(flags(bundle,out)+['--mode','verified','--reference',str(bundle[3])])==0
    result=json.loads((out/'result.json').read_text())
    assert result['upload_context']['training_exposure']=='HELD_OUT_BY_FOLD_2'
    assert seen[0][0]==bundle[3]


def test_real_terminal_progress_display_success(monkeypatch):
    # Rich renders the actual dynamic panel; no fabricated inference progress.
    from io import StringIO
    output=StringIO();terminal=studio.Terminal()
    terminal.console=studio.console_for(file=output,force_terminal=True,width=90)
    terminal.rich=True
    from contextlib import contextmanager
    @contextmanager
    def deterministic_live(display, **kwargs):
        # Exercise the real display renderer without relying on a timed refresh
        # from a transient Live screen in a noninteractive CI process.
        kwargs['console'].print(display)
        yield
    monkeypatch.setattr(studio,'Live',deterministic_live)
    terminal.heading()
    with terminal.stage(2,'Synthetic stage'):pass
    assert 'Synthetic stage' in output.getvalue()
    assert 'RUN / 02 OF 04' in output.getvalue()
