"""MRI review identity, preprocessing, native geometry and interface routing."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pansegai.inference.mri import MRIReviewBackend, validate_mri_review_request
from pansegai.inference.io import load_mri_image
from pansegai.inference.runner import run_inference
from pansegai.cli.main import main
import pansegai.inference.backends as backends
import pansegai.web.app as web
from pansegai.web.slice_stack import export_slice_stack


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    root = tmp_path/'review'; root.mkdir()
    results = tmp_path/'results'
    model = results/'Dataset902_PanSegAIMRIT2'/'nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres'
    fold = model/'fold_0'; fold.mkdir(parents=True)
    checkpoint=fold/'checkpoint_final.pth'; checkpoint.write_bytes(b'verified-test-checkpoint')
    plans=model/'plans.json'; plans.write_text(json.dumps({'configurations':{'3d_fullres':{'normalization_schemes':['ZScoreNormalization']}}}))
    dataset=model/'dataset.json'; dataset.write_text(json.dumps({'channel_names':{'0':'T2'},'labels':{'background':0,'pancreas':1}}))
    pre=tmp_path/'pre.json';pre.write_text('{}')
    image=tmp_path/'CASE_0000.nii.gz';ref=tmp_path/'CASE.nii.gz'
    values=np.arange(336,dtype=np.float32).reshape(6,7,8)*30
    affine=np.array([[-1.2,0,0,42],[0,1.4,0,-30],[0,0,4.4,7],[0,0,0,1]])
    nib.save(nib.Nifti1Image(values,affine),image)
    nib.save(nib.Nifti1Image((values>3000).astype(np.uint8),affine),ref)
    manifest=tmp_path/'manifest.csv'
    row={'derived_case_id':'CASE','dataset_role':'DEVELOPMENT','technical_disposition':'ELIGIBLE','manifest_status':'FROZEN','cv_fold':'0','target_version':'mri_source_v1'}
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
    integrity=tmp_path/'integrity.json';integrity.write_text(json.dumps({'images/CASE.nii.gz':sha(image),'labels/CASE.nii.gz':sha(ref)}))
    snapshot=tmp_path/'snapshot.json'
    snapshot.write_text(json.dumps({'modality':'MRI_T2','target':{'mapping':{'0':0,'1':1}},'folds':[{'fold':0,'checkpoint_sha256':sha(checkpoint)}],'plans_sha256':sha(plans),'dataset_sha256':sha(dataset),'protocol_manifest_sha256':sha(manifest),'preprocessing_contract_sha256':sha(pre)}))
    contract={'scope':'MRI_T2_DEVELOPMENT_REVIEW_ONLY','release_approved':False,'modality':'MRI_T2','target_mapping':{'0':0,'1':1},'target_mapping_version':'mri_source_v1','fold':0,'trainer':'nnUNetTrainer_100epochs','configuration':'3d_fullres','dataset_id':902,'plans_identifier':'nnUNetPlans','checkpoint_path':str(checkpoint),'checkpoint_final_sha256':sha(checkpoint),'results_root':str(results),'plans_sha256':sha(plans),'dataset_sha256':sha(dataset),'model_dataset_sha256':sha(dataset),'trained_dataset_path':str(dataset),'snapshot_path':str(snapshot),'snapshot_sha256':sha(snapshot),'preprocessing_contract_path':str(pre),'preprocessing_contract_sha256':sha(pre),'artifact_integrity_path':str(integrity),'artifact_integrity_sha256':sha(integrity),'frozen_manifest_sha256':sha(manifest),'review_cases':{'CASE':{'image_relative_path':'images/CASE.nii.gz','mask_relative_path':'labels/CASE.nii.gz','image_sha256':sha(image),'mask_sha256':sha(ref)}}}
    (root/'mri_review_contract.json').write_text(json.dumps(contract))
    calls=[]
    def command(args, **kwargs):
        calls.append((args,kwargs))
        inputdir=Path(args[args.index('-i')+1]);outputdir=Path(args[args.index('-o')+1])
        scan=nib.load(inputdir/'pansegai_demo_0000.nii.gz')
        mask=(np.asanyarray(scan.dataobj)>3000).astype(np.uint8)
        nib.save(nib.Nifti1Image(mask,scan.affine),outputdir/'pansegai_demo.nii.gz')
    monkeypatch.setattr(backends.shutil,'which',lambda name:'/test/nnUNetv2_predict')
    monkeypatch.setattr(backends.subprocess,'run',command)
    from pansegai.inference.cancellation import RunCancellation
    monkeypatch.setattr(RunCancellation,'run',lambda self,args,*,env: command(args,env=env))
    import pansegai.inference.mri as mri
    monkeypatch.setattr(mri,'version',lambda name:'2.8.1')
    # Avoid replacing subprocess for provenance git queries in this fixture.
    monkeypatch.setenv('PANSEGAI_CODE_REVISION','synthetic-test')
    return SimpleNamespace(root=root,image=image,ref=ref,manifest=manifest,contract=contract,calls=calls)


def test_verified_mri_request_requires_held_out_fold_and_exact_derived_bytes(bundle):
    verified=validate_mri_review_request(input_path=bundle.image,model_root=bundle.root,protocol_manifest=bundle.manifest,case_id='CASE')
    assert verified.contract['fold']==0
    bundle.image.write_bytes(b'wrong')
    with pytest.raises(ValueError,match='differs'):
        validate_mri_review_request(input_path=bundle.image,model_root=bundle.root,protocol_manifest=bundle.manifest,case_id='CASE')


@pytest.mark.parametrize('change', ['checkpoint','normalization','target','release','fold'])
def test_bad_binding_is_rejected(bundle,change):
    c=bundle.contract
    if change=='checkpoint':Path(c['checkpoint_path']).write_bytes(b'changed')
    elif change=='normalization':
        plans=Path(c['checkpoint_path']).parent.parent/'plans.json';plans.write_text('{}')
    elif change=='target':c['target_mapping']['2']=1
    elif change=='release':c['release_approved']=True
    else:c['fold']=1
    (bundle.root/'mri_review_contract.json').write_text(json.dumps(c))
    with pytest.raises(ValueError):MRIReviewBackend(bundle.root)._load_contract()
    assert bundle.calls==[]


def test_mri_backend_uses_trained_plan_cpu_and_native_grid(bundle,tmp_path):
    backend=MRIReviewBackend(bundle.root,demo_case_id='CASE',disable_tta=True)
    result=run_inference(bundle.image,tmp_path/'mask.nii.gz',backend=backend,device='cpu',modality='MRI_T2')
    mask=nib.load(result.mask_path);image=nib.load(bundle.image)
    np.testing.assert_allclose(mask.affine,image.affine)
    assert mask.shape==image.shape
    assert result.metadata['modality']=='MRI_T2'
    assert result.metadata['backend']['fold']==0
    assert result.metadata['backend']['modality']=='MRI_T2'
    args,kwargs=bundle.calls[0]
    assert args[args.index('-d')+1]=='902'
    assert args[args.index('-f')+1]=='0'
    assert args[args.index('-device')+1]=='cpu'
    assert '--disable_tta' in args
    assert 'pansegai.inference.sequential_worker' in args
    assert result.metadata['backend']['io_execution'] == 'upstream_sequential'
    assert kwargs['env']['nnUNet_results']==bundle.contract['results_root']


def test_mri_viewer_uses_volume_contrast_not_hu(bundle,tmp_path):
    out=tmp_path/'view';out.mkdir()
    stack=export_slice_stack(bundle.image,bundle.ref,None,out,modality='MRI_T2')
    assert stack['modality']=='MRI_T2'
    assert 'percentile' in stack['display_normalization']
    assert stack['window_width']>400
    from PIL import Image
    pixels=np.asarray(Image.open(out/'slices/0004_ct.png'))
    assert len(np.unique(pixels))>10


def test_constant_or_4d_mri_is_rejected(tmp_path):
    for shape in [(3,4,5),(3,4,5,2)]:
        path=tmp_path/'bad.nii';nib.save(nib.Nifti1Image(np.zeros(shape),np.eye(4)),path)
        with pytest.raises(ValueError):load_mri_image(path)


def test_cli_mri_review_executes_only_opted_in_verified_case(bundle,tmp_path,capsys):
    args=['infer','--model','nnunet','--modality','MRI_T2','--input',str(bundle.image),'--output',str(tmp_path/'mask.nii.gz'),'--model-bundle',str(bundle.root),'--protocol-manifest',str(bundle.manifest),'--review-case-id','CASE','--device','cpu']
    assert main(args)==2
    assert not bundle.calls
    assert main([*args,'--mri-review','--disable-tta'])==0
    data=json.loads((tmp_path/'mask.json').read_text())
    assert data['model_selection']['modality']=='MRI_T2'
    assert data['model_selection']['fold']==0
    assert data['prediction_measurements']['prediction_volume_ml']>0
    assert data['comparison_status']=='NOT_EVALUATED_NO_REFERENCE'


@pytest.fixture
def api(bundle,tmp_path,monkeypatch):
    # Native process routing has separate backend coverage above; HTTP tests
    # exercise the actual MRI validator, runner, renderer and saved-result path.
    def predict(self,image,*,device):
        from pansegai.inference.backends import BackendResult
        return BackendResult(nib.Nifti1Image((np.asanyarray(image.dataobj)>3000).astype(np.uint8),image.affine),{'name':'nnunetv2','fold':0,'modality':'MRI_T2','checkpoint_sha256':bundle.contract['checkpoint_final_sha256'],'test_time_augmentation_enabled':False})
    monkeypatch.setattr(MRIReviewBackend,'predict',predict)
    monkeypatch.setattr(web,'total_adapter_ready',lambda:False)
    return TestClient(web.create_fold2_app(model_root=bundle.root,protocol_manifest=bundle.manifest,output_root=tmp_path/'web',device='cpu',mri_review=True))


def test_mri_catalog_does_not_enable_ct_or_comparator(api):
    assert api.get('/healthz').json()['default_modality']=='MRI_T2'
    catalog=api.get('/api/models?modality=MRI_T2').json()['models']
    assert [x['id'] for x in catalog if x['available']]==['nnunet']
    assert next(x for x in catalog if x['id']=='nnunet')['review_only']
    assert not any(x['available'] for x in api.get('/api/models?modality=CT').json()['models'])


@pytest.mark.parametrize('modality,model,mode', [('CT','nnunet','verified'),('MRI_T2','totalsegmentator','verified'),('MRI_T2','nnunet','general')])
def test_review_server_rejects_wrong_modality_model_or_general_upload(api,bundle,modality,model,mode):
    response=api.post('/api/infer',data={'case_id':'CASE','modality':modality,'model':model,'mode':mode},files={'image':('scan.nii.gz',bundle.image.read_bytes())})
    assert response.status_code==400
    assert api.get('/api/results').json()==[]


@pytest.mark.parametrize('with_reference',[False,True])
def test_mri_api_metrics_and_saved_result_use_mri_geometry(api,bundle,with_reference):
    files={'image':('scan.nii.gz',bundle.image.read_bytes())}
    if with_reference:files['reference']=('reference.nii.gz',bundle.ref.read_bytes())
    response=api.post('/api/infer',data={'case_id':'CASE','modality':'MRI_T2','model':'nnunet','mode':'verified','device':'cpu'},files=files)
    assert response.status_code==200,response.text
    data=response.json()
    assert data['slice_stack']['modality']=='MRI_T2'
    assert data['metrics']['prediction_volume_ml']>0
    assert ('dice' in data['metrics']) is with_reference
    if with_reference:assert data['metrics']['dice']==1
    assert data['provenance']['model_selection']['fold']==0
    assert data['upload_context']['development_review_only']
    saved=api.get(api.get('/api/results').json()[0]['url']).json()
    assert saved['provenance']['model_selection']['modality']=='MRI_T2'


def test_flagged_eligible_case_is_retained_in_review(bundle):
    text=bundle.manifest.read_text().replace(',ELIGIBLE,', ',ELIGIBLE_WITH_FLAG,')
    bundle.manifest.write_text(text)
    bundle.contract['frozen_manifest_sha256']=sha(bundle.manifest)
    snap=Path(bundle.contract['snapshot_path'])
    record=json.loads(snap.read_text());record['protocol_manifest_sha256']=sha(bundle.manifest)
    snap.write_text(json.dumps(record));bundle.contract['snapshot_sha256']=sha(snap)
    (bundle.root/'mri_review_contract.json').write_text(json.dumps(bundle.contract))
    assert validate_mri_review_request(input_path=bundle.image,model_root=bundle.root,protocol_manifest=bundle.manifest,case_id='CASE').manifest_row['technical_disposition']=='ELIGIBLE_WITH_FLAG'


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_mri_comparator_web_preserves_identity_and_has_no_fold(api,bundle,monkeypatch,device):
    monkeypatch.setattr(web,'total_adapter_ready',lambda:True)
    monkeypatch.setattr(web,'choose_device',lambda value,**kwargs:value)
    captured=[]
    def predict(self,image,*,device):
        from pansegai.inference.backends import BackendResult
        captured.append((self.task,self.fast,self.cancellation is not None,device))
        return BackendResult(nib.Nifti1Image((np.asanyarray(image.dataobj)>3000).astype(np.uint8),image.affine),{'name':'totalsegmentator','settings':{'task':'total_mr','roi_subset':None,'fast':False}})
    monkeypatch.setattr(backends.TotalSegmentatorBackend,'predict',predict)
    catalog=api.get('/api/models?modality=MRI_T2').json()['models']
    total=next(x for x in catalog if x['id']=='totalsegmentator')
    assert total['available'] and total['review_only'] and 'binding' not in total
    response=api.post('/api/infer',data={'case_id':'CASE','modality':'MRI_T2','model':'totalsegmentator','mode':'verified','device':device},files={'image':('scan.nii.gz',bundle.image.read_bytes())})
    assert response.status_code==200,response.text
    data=response.json()
    assert captured==[('total_mr',False,True,device)]
    assert data['upload_context']['training_exposure']=='UNKNOWN_PRETRAINING_EXPOSURE'
    assert data['provenance']['model_selection']['fold'] is None
    assert data['provenance']['model_selection']['checkpoint_sha256'] is None
    assert data['slice_stack']['modality']=='MRI_T2'
    assert data['metrics']['prediction_volume_ml']>0 and 'dice' not in data['metrics']


def test_mri_comparator_refuses_fast_or_general_mode(api,bundle,monkeypatch):
    monkeypatch.setattr(web,'total_adapter_ready',lambda:True)
    for extras in [{'totalseg_fast':'true'},{'mode':'general'}]:
        response=api.post('/api/infer',data={'case_id':'CASE','modality':'MRI_T2','model':'totalsegmentator','mode':'verified',**extras},files={'image':('scan.nii.gz',bundle.image.read_bytes())})
        assert response.status_code==400
    assert api.get('/api/results').json()==[]


def test_cli_mri_comparator_routes_task_and_never_claims_fold(bundle,tmp_path,monkeypatch):
    calls=[]
    def predict(self,image,*,device):
        from pansegai.inference.backends import BackendResult
        calls.append((self.task,self.fast,self.cancellation is not None,device))
        return BackendResult(nib.Nifti1Image((np.asanyarray(image.dataobj)>3000).astype(np.uint8),image.affine),{'name':'totalsegmentator','settings':{'task':'total_mr','roi_subset':None,'fast':False}})
    monkeypatch.setattr(backends.TotalSegmentatorBackend,'predict',predict)
    assert main(['infer','--model','totalsegmentator','--modality','MRI_T2','--mri-review','--input',str(bundle.image),'--output',str(tmp_path/'mask.nii.gz'),'--model-bundle',str(bundle.root),'--protocol-manifest',str(bundle.manifest),'--review-case-id','CASE','--device','cpu'])==0
    assert calls==[('total_mr',False,True,'cpu')]
    data=json.loads((tmp_path/'mask.json').read_text())
    assert data['model_selection']['fold'] is None
    assert data['model_selection']['checkpoint_sha256'] is None
    assert data['training_exposure']=='UNKNOWN_PRETRAINING_EXPOSURE'


@pytest.mark.parametrize('task,modality',[('total','MRI_T2'),('total_mr','CT')])
def test_runner_refuses_cross_modality_comparator_task(bundle,tmp_path,task,modality):
    with pytest.raises(ValueError,match='does not match'):
        run_inference(bundle.image,tmp_path/'wrong.nii.gz',backend=backends.TotalSegmentatorBackend(task=task),device='cpu',modality=modality)
    assert not (tmp_path/'wrong.nii.gz').exists()
