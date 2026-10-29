"""Run records must prove success, not merely repeat a child's exit status."""
import csv
import json
from pathlib import Path

import pytest
from pansegai.cli import run_records as records


@pytest.mark.parametrize('problem',['units','reference_labels','reference_units'])
def test_input_safety_is_shared_by_both_interfaces(tmp_path,problem):
    import nibabel as nib
    import numpy as np
    scan=tmp_path/'scan.nii.gz';image=nib.Nifti1Image(np.arange(60,dtype=np.float32).reshape(3,4,5),np.eye(4))
    if problem!='units':image.header.set_xyzt_units('mm')
    nib.save(image,scan)
    ref=tmp_path/'ref.nii.gz';reference=nib.Nifti1Image(np.ones((3,4,5),dtype=np.uint8)*(3 if problem=='reference_labels' else 1),np.eye(4))
    reference.header.set_xyzt_units('meter' if problem=='reference_units' else 'mm');nib.save(reference,ref)
    reason={'units':'declared millimetre','reference_labels':'Unsupported reference labels','reference_units':'spatial units conflict'}[problem]
    with pytest.raises(ValueError,match=reason):records.validate_request(scan,'MRI_T2',ref)


@pytest.fixture
def completed(tmp_path,monkeypatch):
    from pansegai.evaluation import acceptance
    calls=[]
    monkeypatch.setattr(acceptance,'verify_saved_run',lambda p:calls.append(p) or {'status':'PASS'})
    model={'checkpoint_final_sha256':'a'*64,'model_freeze_sha256':'b'*64}
    metadata={'resolved_device':'cpu','modality':'MRI_T2','network_policy':'PYTHON_NETWORK_DENIED',
        'backend':{'checkpoint_sha256':'a'*64},'model_selection':{'model_freeze_sha256':'b'*64},
        'output':{'sha256':'c'*64}}
    (tmp_path/'scan_pancreas.json').write_text(json.dumps(metadata))
    folder=tmp_path/'scan_report';folder.mkdir()
    for name in ['index.html','static-overlays.html','overlay_axial.png','overlay_coronal.png','overlay_sagittal.png']:
        (folder/name).write_bytes(b'synthetic report placeholder')
    return tmp_path,model,metadata,calls


def test_saved_outputs_are_independently_verified_before_receipt(completed):
    folder,model,expected,calls=completed
    metadata,evidence=records.verify_output(folder,'scan',model,'MRI_T2')
    assert metadata==expected and evidence['mask_sha256']=='c'*64
    assert calls==[folder/'scan_pancreas.json'] and len(evidence['metadata_sha256'])==64


@pytest.mark.parametrize('field',['resolved_device','modality','network_policy','checkpoint','freeze','report'])
def test_specific_saved_output_corruption_is_not_success(completed,field):
    folder,model,data,_=completed
    reason='Saved run differs'
    if field=='checkpoint':data['backend']['checkpoint_sha256']='d'*64
    elif field=='freeze':data['model_selection']['model_freeze_sha256']='e'*64
    elif field=='report':
        (folder/'scan_report/index.html').unlink();reason='Expected saved review output is missing: index.html'
    else:data[field]='wrong'
    (folder/'scan_pancreas.json').write_text(json.dumps(data))
    with pytest.raises(ValueError,match=reason):records.verify_output(folder,'scan',model,'MRI_T2')


@pytest.mark.parametrize('code',[0,1,130])
def test_direct_and_guided_records_share_schema_and_failed_runs_never_succeed(tmp_path,code):
    scan=tmp_path/'scan.nii.gz';scan.write_bytes(b'synthetic bytes, not inference')
    model={'checkpoint_final_sha256':'a'*64,'model_freeze_sha256':'b'*64}
    for interface in ['direct','guided']:
        out=tmp_path/interface;out.mkdir()
        record=records.receipt(code=code,modality='MRI_T2',input_path=scan,started_utc='test',seconds=1,
            command=['pansegai',str(scan),'--out',str(out)],readiness={'models':{'MRI_T2':model}},interface=interface)
        records.publish(out,record)
        assert record['schema_version']==1 and record['status']==('SUCCESS' if code==0 else 'FAILED')
        assert json.loads((out/'run-receipt.json').read_text())==record
        with (out/'run_registry.csv').open() as stream: rows=list(csv.DictReader(stream))
        assert len(rows)==1 and rows[0]['status']==record['status']
        assert rows[0]['exit_code']==str(code) and rows[0]['input_sha256']==record['input_sha256']
        before=(out/'run-receipt.json').read_bytes()
        with pytest.raises(ValueError,match='never overwritten'):records.publish(out,record)
        assert (out/'run-receipt.json').read_bytes()==before


def test_bad_serialisation_cannot_publish_a_success_receipt(tmp_path):
    with pytest.raises(ValueError,match='Out of range float'):records.publish(tmp_path,{'duration':float('nan')})
    assert list(tmp_path.iterdir())==[]


@pytest.mark.parametrize('name,expected',[('scan.nii.gz','scan'),('SCAN.NII.GZ','SCAN'),('a scan.nii','a scan')])
def test_case_names_do_not_include_compression_suffix(name,expected):
    assert records.stem(Path(name))==expected
