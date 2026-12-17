from pathlib import Path
import json
import nibabel as nib
import numpy as np
import pytest
from pansegai.evaluation.acceptance import verify_saved_run,digest
from pansegai.cli.main import main

def run(tmp_path,name='cpu',mask=None):
    root=tmp_path/name;root.mkdir()
    image=tmp_path/'scan.nii.gz'
    if not image.exists():nib.save(nib.Nifti1Image(np.arange(120,dtype=np.int16).reshape(4,5,6),np.diag([.8,.9,2.,1.])),image)
    a=nib.load(image);data=(np.asarray(a.dataobj)>60).astype(np.uint8) if mask is None else mask
    output=root/'mask.nii.gz';nib.save(nib.Nifti1Image(data,a.affine),output)
    m={'status':'success','modality':'CT','resolved_device':name,'input':{'path':str(image),'sha256':digest(image),'shape':list(a.shape),'affine':a.affine.tolist()},'output':{'mask_path':str(output),'sha256':digest(output),'shape':list(a.shape)},'runtime_seconds':{'total_until_metadata':20.},'backend':{'checkpoint_sha256':'a'*64,'target_mapping':{'0':0,'1':1,'2':1},'configuration':'3d_fullres','test_time_augmentation_enabled':True}}
    p=root/'mask.json';p.write_text(json.dumps(m));return p,m,output

def test_geometry_hashes_and_absent_device_comparison_are_explicit(tmp_path):
    p,m,_=run(tmp_path);r=verify_saved_run(p)
    assert r['status']=='PASS' and r['device_consistency']['status']=='NOT_EVALUATED'
    assert r['runtime']['status']=='NOT_EVALUATED'

def test_budget_failure_is_a_real_failure(tmp_path):
    p,_,_=run(tmp_path);assert verify_saved_run(p,max_runtime_seconds=10)['status']=='FAIL'

@pytest.mark.parametrize('budget',[0,-1,float('nan'),float('inf')])
def test_invalid_budget_refused(tmp_path,budget):
    p,_,_=run(tmp_path)
    with pytest.raises(ValueError, match='Runtime budget must be positive and finite'):
        verify_saved_run(p,max_runtime_seconds=budget)

def test_cpu_gpu_equal_and_disagreement_failures(tmp_path):
    p,_,_=run(tmp_path);q,_,_=run(tmp_path,'cuda');r=verify_saved_run(p,comparison_metadata=q)
    assert r['device_consistency']['bitwise_equal'] and r['status']=='PASS'
    q,m,path=run(tmp_path,'cuda_bad',np.zeros((4,5,6),dtype=np.uint8));m['resolved_device']='cuda';q.write_text(json.dumps(m))
    assert verify_saved_run(p,comparison_metadata=q)['status']=='FAIL'

def test_changed_checkpoint_is_not_a_device_comparison(tmp_path):
    p,_,_=run(tmp_path);q,m,_=run(tmp_path,'cuda');m['backend']['checkpoint_sha256']='b'*64;q.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='match input'):verify_saved_run(p,comparison_metadata=q)

def test_actual_device_pair_required(tmp_path):
    p,_,_=run(tmp_path);q,m,_=run(tmp_path,'other');m['resolved_device']='cpu';q.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='actual CPU'):verify_saved_run(p,comparison_metadata=q)

def test_tampered_artifact_refused(tmp_path):
    p,_,output=run(tmp_path);output.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash changed'):verify_saved_run(p)

def test_binary_output_and_affine_are_checked_even_with_updated_hash(tmp_path):
    p,m,out=run(tmp_path);nib.save(nib.Nifti1Image(np.full((4,5,6),2,dtype=np.uint8),np.diag([.8,.9,2.,1.])),out);m['output']['sha256']=digest(out);p.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='binary'):verify_saved_run(p)

def test_cli_outputs_machine_readable_acceptance_without_overwrite(tmp_path):
    p,_,_=run(tmp_path);out=tmp_path/'report.json'
    assert main(['verify-run','--metadata',str(p),'--output',str(out)])==0
    assert json.loads(out.read_text())['checks']['native_grid']=='PASS'
    assert main(['verify-run','--metadata',str(p),'--output',str(out)])==2


def test_relocated_web_artifacts_require_matching_hashes_without_rewriting_metadata(tmp_path):
    import shutil
    p,m,output=run(tmp_path)
    original=p.read_bytes()
    source=Path(m['input']['path'])
    moved_image=tmp_path/'original-scan.nii.gz';shutil.move(source,moved_image)
    moved_mask=tmp_path/'downloaded-mask.nii.gz';shutil.move(output,moved_mask)
    with pytest.raises(ValueError,match='Use --input'):
        verify_saved_run(p)
    report=tmp_path/'relocated.json'
    command=['verify-run','--metadata',str(p),'--input',str(moved_image),
             '--prediction',str(moved_mask),'--output',str(report)]
    assert main(command)==0
    result=json.loads(report.read_text())
    assert result['status']=='PASS'
    assert result['artifact_locations']['input']['override'] is True
    assert result['artifact_locations']['prediction']['override'] is True
    assert p.read_bytes()==original
    moved_image.write_bytes(b'not the original scan')
    with pytest.raises(ValueError,match='recorded hash changed'):
        verify_saved_run(p,input_path=moved_image,prediction_path=moved_mask)


def test_comparison_overrides_keep_input_model_and_device_checks(tmp_path):
    p,m,mask=run(tmp_path);q,n,other=run(tmp_path,'cuda')
    image=Path(m['input']['path']);relocated=tmp_path/'scan-new.nii.gz';image.rename(relocated)
    assert verify_saved_run(p,comparison_metadata=q,input_path=relocated,
                            comparison_input_path=relocated)['device_consistency']['status']=='PASS'
    n['backend']['checkpoint_sha256']='b'*64;q.write_text(json.dumps(n))
    with pytest.raises(ValueError,match='match input'):
        verify_saved_run(p,comparison_metadata=q,input_path=relocated,comparison_input_path=relocated)
    with pytest.raises(ValueError,match='require --comparison-run'):
        verify_saved_run(p,input_path=relocated,comparison_input_path=relocated)
