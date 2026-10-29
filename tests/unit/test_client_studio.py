"""Synthetic menu checks; no neural inference or new accuracy evidence."""
from types import SimpleNamespace
from pathlib import Path
import pytest
from pansegai.cli import client_studio, studio, client
from pansegai.cli.main import main

@pytest.mark.parametrize('modality,fold',[('CT',0),('MRI_T2',1)])
def test_menu_uses_current_case_and_locked_model(tmp_path,monkeypatch,modality,fold):
    config=tmp_path/'handover/routes.json';config.parent.mkdir()
    relative='demo_mri_replay' if modality=='MRI_T2' else 'handover/validation/ct'
    folder=tmp_path/relative;folder.mkdir(parents=True,exist_ok=True)
    for name in ['scan.nii.gz','reference.nii.gz']:(folder/name).touch()
    args=SimpleNamespace(config=config,modality=None,input=None,out=None,reference=None)
    answers=iter([modality,'demo','bundled',str(tmp_path/'new'),True])
    monkeypatch.setattr(studio.sys.stdin,'isatty',lambda:True)
    monkeypatch.setattr(studio,'_answer',lambda q:next(answers))
    readiness={'models':{'CT':{'fold':0,'checkpoint_final_sha256':'CT-checkpoint'},'MRI_T2':{'fold':1,'checkpoint_final_sha256':'MRI-checkpoint'}}}
    client_studio.collect_run(args,readiness)
    assert args.modality==modality and args.input==folder/'scan.nii.gz'
    assert args.reference==folder/'reference.nii.gz' and not args.out.exists()
    # No menu action mutates the frozen recipe or writes a prediction.
    assert not hasattr(args,'disable_tta')

def test_client_studio_dispatches_to_guarded_runner(monkeypatch):
    calls=[]
    monkeypatch.setattr(client,'main',lambda args:calls.append(args) or 130)
    assert main(['client-studio','--config','sealed.json'])==130
    assert calls==[['--interactive','--config','sealed.json']]

def test_nonterminal_menu_refuses(monkeypatch):
    monkeypatch.setattr(studio.sys.stdin,'isatty',lambda:False)
    with pytest.raises(ValueError,match='interactive terminal'):
        client_studio.collect_run(None,None)

def test_result_shows_reference_score_and_png_links(capsys,tmp_path):
    client_studio.show_result({'comparison_metrics':{'dice':0.876301},'prediction_measurements':{'prediction_volume_ml':93.4077}},tmp_path,{'elapsed_seconds':273.59,'checkpoint_sha256':'MRI-hash'})
    output=capsys.readouterr().err
    assert '0.876301' in output and '93.4077' in output and 'overlay_axial.png' in output

@pytest.mark.parametrize('existing,confirm',[(True,True),(False,False)])
def test_existing_output_or_declined_run_never_starts(tmp_path,monkeypatch,existing,confirm):
    config=tmp_path/'handover/routes.json';config.parent.mkdir()
    folder=tmp_path/'demo_mri_replay';folder.mkdir()
    for name in ['scan.nii.gz','reference.nii.gz']:(folder/name).touch()
    out=tmp_path/'output'
    if existing:out.mkdir();(out/'keep.txt').write_text('keep')
    args=SimpleNamespace(config=config,modality=None,input=None,out=None,reference=None)
    answers=iter(['MRI_T2','demo','bundled',str(out),confirm])
    monkeypatch.setattr(studio.sys.stdin,'isatty',lambda:True)
    monkeypatch.setattr(studio,'_answer',lambda q:next(answers))
    readiness={'models':{'CT':{'fold':0,'checkpoint_final_sha256':'CT'},'MRI_T2':{'fold':1,'checkpoint_final_sha256':'MRI'}}}
    with pytest.raises(ValueError if existing else KeyboardInterrupt):
        client_studio.collect_run(args,readiness)
    if existing:assert (out/'keep.txt').read_text()=='keep'
    else:assert not out.exists()

def test_current_banner_has_version_and_correct_folds():
    from io import StringIO
    from pansegai import __version__
    stream=StringIO();console=studio.console_for(file=stream,force_terminal=True,width=110)
    console.print(studio.banner('CT fold 0 / MRI T2 fold 1'))
    output=stream.getvalue()
    assert __version__ in output and 'CT fold 0 / MRI T2 fold 1' in output
    assert 'Fold 02' not in output and '0.3.1' not in output

def test_uncertain_modality_exits_before_loading_any_scan(monkeypatch):
    monkeypatch.setattr(studio.sys.stdin,'isatty',lambda:True)
    monkeypatch.setattr(studio,'_answer',lambda q:'UNKNOWN')
    readiness={'models':{'CT':{'fold':0},'MRI_T2':{'fold':1}}}
    with pytest.raises(ValueError,match='uncertain or unsupported'):
        client_studio.collect_run(SimpleNamespace(modality=None),readiness)

def test_menu_not_opened_if_sealed_model_preflight_fails(monkeypatch):
    monkeypatch.setattr(client,'preflight',lambda p:(_ for _ in ()).throw(ValueError('changed checkpoint')))
    monkeypatch.setattr(client_studio,'collect_run',lambda *a:pytest.fail('Must not open menu after a failed model check'))
    assert client.main(['--interactive'])==2

def test_no_reference_result_does_not_invent_dice(capsys,tmp_path):
    client_studio.show_result({'prediction_measurements':{'prediction_volume_ml':4}},tmp_path,{'elapsed_seconds':1,'checkpoint_sha256':'test'})
    output=capsys.readouterr().err
    assert 'Not evaluated' in output and 'dice' not in output.lower()
