from pathlib import Path
import json
import nibabel as nib
import numpy as np
import pytest
from pansegai.cli.main import main
import pansegai.cli.main as cli
from pansegai.inference.backends import TotalSegmentatorBackend,BackendResult

@pytest.fixture
def scan(tmp_path,monkeypatch):
    path=tmp_path/'example.nii.gz';x=np.arange(120,dtype=np.int16).reshape(4,5,6)
    nib.save(nib.Nifti1Image(x,np.diag([.8,.9,2.,1.])),path)
    monkeypatch.setattr(cli,'choose_device',lambda *a,**k:'cpu')
    monkeypatch.setattr(TotalSegmentatorBackend,'predict',lambda self,image,device:BackendResult(nib.Nifti1Image((np.asarray(image.dataobj)>60).astype(np.uint8),image.affine),{'name':'totalsegmentator','settings':{'task':'total'}}))
    return path

def test_positional_directory_command_exports_real_mask_and_no_reference_measurements(scan,tmp_path,capsys):
    folder=tmp_path/'fresh/results'
    assert main([str(scan),'--out',str(folder),'--device','cpu'])==0
    p=folder/'example_pancreas.nii.gz';metadata=json.loads((folder/'example_pancreas.json').read_text())
    assert p.is_file();assert metadata['comparison_status']=='NOT_EVALUATED_NO_REFERENCE'
    page=(folder/'example_report/index.html').read_text(encoding='utf-8')
    assert 'id="slice-data"' in page and 'id="surface-data"' in page
    for name in ['overlay_axial.png','overlay_coronal.png','overlay_sagittal.png','static-overlays.html']:
        assert (folder/'example_report'/name).is_file()
    assert 'Five axial views' in (folder/'example_report/static-overlays.html').read_text()
    assert metadata['prediction_measurements']['prediction_volume_ml']>0
    assert 'Not evaluated' in capsys.readouterr().out
    assert main([str(scan),'--out',str(folder),'--device','cpu'])==2

def test_directory_reference_report_preserves_overlap_and_boundary_metrics(scan,tmp_path,capsys):
    ref=tmp_path/'reference.nii.gz';image=nib.load(scan)
    nib.save(nib.Nifti1Image((np.asarray(image.dataobj)>60).astype(np.uint8)*2,image.affine),ref)
    folder=tmp_path/'results'
    assert main([str(scan),'--out',str(folder),'--reference',str(ref),'--device','cpu'])==0
    m=json.loads((folder/'example_report/metrics.json').read_text())
    assert m['dice']==1 and m['iou']==1 and m['recall']==1 and m['hd95_mm']==0
    assert m['per_class_dice']['1']==1
    metadata=json.loads((folder/'example_pancreas.json').read_text())
    assert metadata['comparison_status']=='EVALUATED'
    assert metadata['comparison_metrics']['dice']==1
    assert 'hd95_mm' in capsys.readouterr().out

def test_explicit_infer_accepts_directory_output(scan,tmp_path):
    assert main(['infer','--input',str(scan),'--out',str(tmp_path/'results'),'--device','cpu'])==0

def test_rejects_input_as_output_directory(scan,capsys):
    assert main([str(scan),'--out',str(scan)])==2
    assert 'cannot be the input' in capsys.readouterr().err

def test_wrong_extension_is_clear_and_does_not_run(tmp_path,capsys):
    image=tmp_path/'wrong.txt';image.write_text('not a scan')
    assert main([str(image),'--out',str(tmp_path/'out')])==2
    assert '.nii or .nii.gz' in capsys.readouterr().err

def test_four_dimensional_image_rejected(tmp_path,capsys):
    image=tmp_path/'four.nii.gz';nib.save(nib.Nifti1Image(np.zeros((2,3,4,2)),np.eye(4)),image)
    assert main([str(image),'--out',str(tmp_path/'out'),'--device','cpu'])==2
    assert '3D' in capsys.readouterr().err
