"""Observed missing-path diagnosis and unchanged image-bound modality rules."""
from pathlib import Path
import hashlib,json
import pytest
from pansegai.cli import entrypoint
from pansegai.inference.cli_routing import configure_inference
from types import SimpleNamespace


def test_managed_missing_scan_is_not_misdiagnosed_as_modality(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(entrypoint,'managed_routes',lambda:tmp_path/'routes.json')
    monkeypatch.setattr(entrypoint,'enable_offline',lambda root:None)
    path=tmp_path/'client-assets-2026028.1/scan.nii.gz'
    assert entrypoint.main([str(path),'--out',str(tmp_path/'result')])==2
    text=capsys.readouterr().err
    assert 'Input scan does not exist' in text and 'Modality is uncertain' not in text
    assert not (tmp_path/'result').exists()


def test_existing_scan_without_declaration_still_refuses_modality(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(entrypoint,'managed_routes',lambda:tmp_path/'routes.json')
    monkeypatch.setattr(entrypoint,'enable_offline',lambda root:None)
    image=tmp_path/'uncertain.nii.gz';image.write_bytes(b'not decoded; declaration must be checked first')
    assert entrypoint.main([str(image),'--out',str(tmp_path/'result')])==2
    assert 'Modality is uncertain' in capsys.readouterr().err
    assert not (tmp_path/'result').exists()


def test_correct_mri_path_routes_from_matching_sidecar_without_guessing(tmp_path):
    image=tmp_path/'scan.nii.gz';image.write_bytes(b'synthetic bytes; routing only')
    (tmp_path/'scan.json').write_text(json.dumps({'schema_version':1,'modality':'MRI_T2','input_sha256':hashlib.sha256(image.read_bytes()).hexdigest()}))
    args=SimpleNamespace(input=image,config=None,modality='auto',input_metadata=None)
    configure_inference(args)
    assert args.modality=='MRI_T2'
    assert not args._modality_declaration['sequence_authenticity_verified']
    image.write_bytes(b'changed bytes')
    args.modality='auto'
    with pytest.raises(ValueError,match='SHA-256'):configure_inference(args)
