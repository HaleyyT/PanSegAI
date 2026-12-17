"""Saved-run acceptance checks without training or new inference."""
from pathlib import Path
import hashlib,json,math
import nibabel as nib
import numpy as np
from pansegai.evaluation.geometry import validate_nifti_geometry

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def load_run(metadata_path, *, input_path=None, prediction_path=None):
    metadata_path=Path(metadata_path).expanduser().resolve()
    m=json.loads(metadata_path.read_text())
    if m.get('status')!='success':raise ValueError('Run did not record successful inference.')
    paths={key:Path(override if override is not None else m[section][key]).expanduser().resolve()
           for section,key,override in [('input','path',input_path),('output','mask_path',prediction_path)]}
    for section,key in [('input','path'),('output','mask_path')]:
        path=paths[key]
        if not path.is_file() or digest(path)!=m[section]['sha256']:
            option='--input' if section=='input' else '--prediction'
            raise ValueError(f'{section} file is missing or its recorded hash changed. Use {option} to locate the original hash-matching file; metadata is never rewritten.')
    a=nib.load(paths['path']);b=nib.load(paths['mask_path']);validate_nifti_geometry(b,a)
    for image in [a,b]:
        if len(image.shape)!=3:raise ValueError('Run images must be3D.')
    data=np.asarray(b.dataobj)
    if not np.isfinite(data).all() or not np.isin(data,[0,1]).all():raise ValueError('Output labels must be binary0/1.')
    for section,image in [('input',a),('output',b)]:
        if list(image.shape)!=m[section]['shape']:raise ValueError('Recorded shape differs from saved image.')
    expected=np.array(m['input']['affine'])
    if expected.shape!=(4,4) or not np.allclose(expected,a.affine,rtol=0,atol=1e-5):raise ValueError('Recorded input affine differs.')
    runtime=float(m['runtime_seconds']['total_until_metadata'])
    if not math.isfinite(runtime) or runtime<0:raise ValueError('Invalid recorded runtime.')
    return m,a,b,data>0,runtime

def identity(m):
    b=m['backend']
    checkpoints=b.get('checkpoint_sha256') or b.get('member_checkpoint_sha256') or [{'fold':x['fold'],'checkpoint_sha256':x['checkpoint_sha256']} for x in b.get('members',[])]
    if not b.get('target_mapping') or b.get('test_time_augmentation_enabled') is None:raise ValueError('Device comparison requires recorded target and TTA settings.')
    if not checkpoints:raise ValueError('Device comparison requires identified checkpoints; upstream weights need a recorded identity first.')
    return {'input':m['input']['sha256'],'modality':m.get('modality','CT'),'checkpoints':checkpoints,
        'target':b.get('target_mapping'),'target_version':b.get('target_mapping_version'),
        'configuration':b.get('configuration'),'trainer':b.get('trainer'),
        'tta':b.get('test_time_augmentation_enabled'),'strategy':b.get('inference_strategy','single'),
        'postprocessing':b.get('postprocessing'),'normalization':b.get('normalization'),'plans_sha256':b.get('plans_sha256'),'nnunet_version':b.get('nnunet_version'),'combination_rule':b.get('combination_rule'),'sliding_window_step':b.get('sliding_window_step'),'gaussian_blending':b.get('gaussian_blending')}

def verify_saved_run(metadata_path,*,comparison_metadata=None,max_runtime_seconds=None,minimum_mask_dice=.999,
                     input_path=None,prediction_path=None,comparison_input_path=None,comparison_prediction_path=None):
    if not math.isfinite(minimum_mask_dice) or not 0<=minimum_mask_dice<=1:raise ValueError('Minimum Dice must be finite and between0and1.')
    if max_runtime_seconds is not None and (not math.isfinite(max_runtime_seconds) or max_runtime_seconds<=0):raise ValueError('Runtime budget must be positive and finite.')
    if comparison_metadata is None and (comparison_input_path is not None or comparison_prediction_path is not None):
        raise ValueError('Comparison file overrides require --comparison-run.')
    m,a,b,mask,runtime=load_run(metadata_path,input_path=input_path,prediction_path=prediction_path)
    result={'schema_version':1,'scope':'technical saved-run acceptance; no clinical or accuracy claim','status':'PASS',
        'metadata_sha256':digest(Path(metadata_path)),'checks':{'file_hashes':'PASS','native_grid':'PASS','binary_labels':'PASS','metadata_geometry':'PASS'},
        'runtime':{'seconds':runtime,'scope':'inference through metadata publication; visualization/startup may be additional','maximum_seconds':max_runtime_seconds,'status':'NOT_EVALUATED' if max_runtime_seconds is None else 'PASS' if runtime<=max_runtime_seconds else 'FAIL'},
        'artifact_locations':{'input':{'path':str(Path(input_path or m['input']['path']).expanduser().resolve()),'override':input_path is not None},
                              'prediction':{'path':str(Path(prediction_path or m['output']['mask_path']).expanduser().resolve()),'override':prediction_path is not None}},
        'device_consistency':{'status':'NOT_EVALUATED','reason':'No paired CPU/CUDA run supplied.'}}
    if result['runtime']['status']=='FAIL':result['status']='FAIL'
    if comparison_metadata is not None:
        n,c,d,other,other_runtime=load_run(comparison_metadata,input_path=comparison_input_path,prediction_path=comparison_prediction_path)
        if identity(m)!=identity(n):raise ValueError('Device runs must match input/checkpoint/target/configuration/TTA/strategy/postprocessing.')
        devices={m.get('resolved_device') or m['backend'].get('requested_device'),n.get('resolved_device') or n['backend'].get('requested_device')}
        if devices!={'cpu','cuda'}:raise ValueError('Device comparison requires one actual CPU run and one actual CUDA run.')
        validate_nifti_geometry(d,b)
        denominator=int(mask.sum()+other.sum());score=2*int((mask&other).sum())/denominator if denominator else 1.
        ok=score>=minimum_mask_dice
        result['device_consistency']={'status':'PASS' if ok else 'FAIL','mask_dice':score,'minimum_mask_dice':minimum_mask_dice,'bitwise_equal':bool(np.array_equal(mask,other)),
            'comparison_metadata_sha256':digest(Path(comparison_metadata)),'note':'Engineering reproducibility tolerance, not reference accuracy; caller must choose tolerance prospectively.'}
        if not ok:result['status']='FAIL'
    return result
