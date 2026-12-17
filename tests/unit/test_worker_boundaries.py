"""Worker adapter contracts with synthetic predictors; no model downloads/GPU."""
import importlib
import json
from pathlib import Path
import socket
import sys
from types import ModuleType, SimpleNamespace

import nibabel as nib
import numpy as np
import pytest


@pytest.fixture
def predictor(monkeypatch):
    torch = pytest.importorskip('torch')
    calls = []
    class Reader:
        def read_images(self, files):
            image = nib.load(files[0])
            return np.asarray(image.dataobj)[None], {'affine': image.affine}
        def write_seg(self, data, output, properties):
            nib.save(nib.Nifti1Image(data.astype(np.uint8), properties['affine']), output)
    class Predictor:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.plans_manager = SimpleNamespace(image_reader_writer_class=Reader)
            self.label_manager = SimpleNamespace(has_regions=False)
        def initialize_from_trained_model_folder(self, *a, **kw):
            calls.append(kw)
        def predict_single_npy_array(self, data, properties, **kw):
            foreground = np.full(data.shape[1:], .75, dtype=np.float32)
            return np.ones(data.shape[1:], dtype=np.uint8), np.stack([1-foreground, foreground])
        def predict_from_files_sequential(self, inputs, outputs, **kw):
            calls.append({'sequential': True, **kw})
            self.predict_from_files(inputs, outputs, **kw)
        def predict_from_files(self, inputs, outputs, **kw):
            calls.append(kw)
            source = next(Path(inputs).iterdir())
            nib.save(nib.load(source), Path(outputs)/source.name.replace('_0000', ''))
    module = ModuleType('nnunetv2.inference.predict_from_raw_data')
    module.nnUNetPredictor = Predictor
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return Predictor, calls


def image(work):
    work.mkdir()
    path = work/'image.nii.gz'
    nib.save(nib.Nifti1Image(np.arange(60, dtype=np.uint8).reshape(3, 4, 5), np.eye(4)), path)
    return path


@pytest.mark.parametrize('device,ending', [('cpu', '.nii.gz'), ('cuda', '.nii')])
def test_frozen_worker_preserves_recipe_geometry_and_provenance(tmp_path, monkeypatch, predictor, device, ending):
    from pansegai.inference import frozen_worker as worker
    torch = pytest.importorskip('torch')
    root = tmp_path/'bundle'; (root/'project_model').mkdir(parents=True)
    (root/'project_model/dataset.json').write_text(json.dumps({'file_ending': ending}))
    work = tmp_path/'work'; image(work)
    contract = dict(modality='MRI_T2', fold=1, folds=[1], checkpoint_final_sha256='checkpoint',
        member_checkpoint_sha256=['checkpoint'], model_freeze_sha256='freeze', model_spec_sha256='spec',
        package_versions={}, runtime_profile='cpu', runtime_profiles={}, runtime_profiles_sha256='runtime',
        target_mapping={'0':0,'1':1}, trainer='trainer')
    model = dict(model_id='synthetic', target_version='v1', package_versions={'nnunetv2':'2.8.1'},
        artifacts=[{'path':'project_model/plans.json','sha256':'plans'}, {'path':'project_model/dataset.json','sha256':'dataset'}])
    monkeypatch.setattr(worker, 'load_binding', lambda *a, **kw:(contract, model, root))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda:True)
    monkeypatch.setattr(socket.socket, 'connect', socket.socket.connect)
    assert worker.main([str(root), str(work), device]) == 0
    record = json.loads((work/'backend.json').read_text())
    assert record['checkpoint_sha256'] == 'checkpoint' and record['postprocessing'] == 'NONE'
    assert record['test_time_augmentation_enabled'] is True
    assert nib.load(work/'prediction.nii.gz').shape == (3,4,5)
    with socket.socket() as sock, pytest.raises(RuntimeError, match='External network'):
        sock.connect(('192.0.2.1', 9))


def test_frozen_worker_rejects_invalid_device_before_predictor(tmp_path, monkeypatch):
    from pansegai.inference import frozen_worker as worker
    monkeypatch.setattr(worker, 'load_binding', lambda *a, **kw:({}, {}, tmp_path))
    with pytest.raises(ValueError, match='CPU or CUDA'):
        worker.main(['bundle', str(tmp_path), 'mps'])


def test_ensemble_worker_keeps_native_mean_and_tta(tmp_path, monkeypatch, predictor):
    worker = importlib.import_module('pansegai.inference.mri_ensemble_worker')
    monkeypatch.setattr(worker, 'nnUNetPredictor', predictor[0])
    monkeypatch.setattr(worker, 'version', lambda name:'2.8.1')
    monkeypatch.setattr(worker, 'load_release_policy', lambda *a:None)
    work=tmp_path/'work'; image(work)
    monkeypatch.setattr(worker, 'load_members', lambda root:[({'fold':i,'checkpoint_final_sha256':str(i),'plans_sha256':'plans'}, {}, tmp_path/f'fold_{i}/checkpoint_final.pth') for i in range(3)])
    monkeypatch.setattr(sys, 'argv', ['worker', str(work), str(tmp_path/'bundle/fold_1'), 'policy', 'cpu', '--disable-tta'])
    worker.main()
    record=json.loads((work/'backend.json').read_text())
    assert record['folds']==[0,1,2] and not record['test_time_augmentation_enabled']
    assert np.asarray(nib.load(work/'mask.nii.gz').dataobj).all()
    monkeypatch.setattr(worker, 'version', lambda name:'wrong')
    with pytest.raises(RuntimeError, match='2.8.1'):worker.main()


@pytest.mark.parametrize('task', ['total', 'total_mr'])
def test_total_worker_local_inventory_and_telemetry(tmp_path, monkeypatch, task):
    from pansegai.inference import total_worker as worker
    from pansegai.inference.backends import BackendResult
    work=tmp_path/'work'; image(work)
    weights=tmp_path/'weights'; folder=weights/'Dataset298_fixture'; folder.mkdir(parents=True)
    (folder/'checkpoint.pth').write_bytes(b'synthetic')
    config=ModuleType('totalsegmentator.config'); config.get_weights_dir=lambda:weights
    api=ModuleType('totalsegmentator.python_api'); api.get_task_config=lambda *a,**kw:{'task_id':298}
    monkeypatch.setitem(sys.modules, 'totalsegmentator.config', config)
    monkeypatch.setitem(sys.modules, 'totalsegmentator.python_api', api)
    monkeypatch.setattr(worker, 'version', lambda name:'2.18.0')
    monkeypatch.setattr(worker.TotalSegmentatorBackend, 'predict', lambda self, img, **kw:BackendResult(img, {}))
    monkeypatch.setattr(sys, 'argv', ['worker', str(work), 'cpu', '--task',task])
    worker.main()
    record=json.loads((work/'backend.json').read_text())
    assert record['usage_telemetry'] is False and len(record['weight_asset_inventory'])==1
    assert record['coarse_roi_crop']==(task=='total')
    monkeypatch.setattr(sys, 'argv', ['worker', str(work), 'cpu', '--task','total_mr','--fast'])
    with pytest.raises(ValueError, match='full-scan'):worker.main()


@pytest.mark.parametrize('modality', ['CT', 'MRI_T2'])
def test_packaged_comparator_blocks_downloads_and_network(tmp_path, monkeypatch, modality):
    from pansegai.inference import pretrained_worker as worker
    pytest.importorskip('torch')
    root=tmp_path/'bundle'; (root/'weights/Dataset298_fixture').mkdir(parents=True)
    work=tmp_path/'work'; image(work)
    binding={'task_ids':{'CT':[298], 'MRI_T2':[298]},'fixed_settings':{'device':'cpu'},
        'tasks':{'CT':'total','MRI_T2':'total_mr'},'files':{'Dataset298_fixture/checkpoint_final.pth':'digest'},'new_CPU_package_profile':'cpu'}
    monkeypatch.setattr(worker, 'load_binding', lambda *a:(binding, root))
    hooks=[]; monkeypatch.setattr(sys, 'addaudithook', hooks.append)
    package=ModuleType('totalsegmentator');package.__path__=[]
    monkeypatch.setitem(sys.modules,'totalsegmentator',package)
    for name in ['libs','python_api','nnunet']:
        mod=ModuleType('totalsegmentator.'+name)
        mod.download_pretrained_weights=lambda *a:None
        monkeypatch.setitem(sys.modules,mod.__name__,mod);setattr(package,name,mod)
    package.nnunet.nnUNetPredictor=type('Predictor', (), {})
    calls=[];package.python_api.totalsegmentator=lambda **kw:calls.append(kw)
    assert worker.main([str(root),str(work),modality])==0
    assert calls[0]['task']==binding['tasks'][modality]
    package.libs.download_pretrained_weights(298)
    with pytest.raises(ValueError, match='downloads are disabled'):package.libs.download_pretrained_weights(999)
    with pytest.raises(PermissionError):hooks[0]('socket.getaddrinfo', ('example.invalid',))
    with socket.socket() as sock, pytest.raises(PermissionError):hooks[0]('socket.connect',(sock,('192.0.2.1',9)))
    record=json.loads((work/'backend.json').read_text())
    assert record['network']=='DENIED'
    assert record['cpu_execution']['preprocessing_multiprocessing'] is False


@pytest.mark.parametrize('failure', [None, 'threads', 'version', 'membership', 'existing', 'regions'])
def test_ensemble_rehearsal_receipt_and_fail_closed_gates(tmp_path, monkeypatch, predictor, failure):
    from pansegai.inference import mri_ensemble_check as check
    scan=image(tmp_path/'input')
    members=[({'fold':i,'checkpoint_final_sha256':str(i), 'plans_sha256':'plans',
        'snapshot_sha256':'snapshot','review_cases':{'CASE':{}} if i==0 else {}}, {}, tmp_path/f'fold_{i}/checkpoint_final.pth') for i in range(3)]
    if failure=='membership':members[1][0]['review_cases']={'CASE':{}}
    monkeypatch.setattr(check,'load_members',lambda p:members)
    monkeypatch.setattr(check,'validate_mri_review_request',lambda **kw:None)
    monkeypatch.setattr(check,'version',lambda p:'wrong' if failure=='version' else '2.8.1')
    output=tmp_path/'out'
    if failure=='existing':output.mkdir()
    if failure=='regions':
        previous=predictor[0].__init__
        def init(self, **kw):
            previous(self,**kw);self.label_manager.has_regions=True
        monkeypatch.setattr(predictor[0],'__init__',init)
    kwargs=dict(bundle_root=tmp_path,input_path=scan,case_id='CASE',protocol_manifest=tmp_path/'manifest.csv',output_root=output,threads=0 if failure=='threads' else 1)
    if failure:
        error, message = {'threads': (ValueError, 'CPU thread count must be positive'),
            'version': (RuntimeError, 'Requires nnunetv2==2.8.1'),
            'membership': (ValueError, 'one verified development case'),
            'existing': (ValueError, 'Output already exists'),
            'regions': (ValueError, 'Region-based targets are not supported')}[failure]
        with pytest.raises(error, match=message):
            check.run_check(**kwargs)
        assert not (output/'technical_receipt.json').exists()
    else:
        record=check.run_check(**kwargs)
        assert record['release_approved'] is False and record['accuracy_evaluated'] is False
        assert [m['input_exposure'] for m in record['members']]==['held_out','training_case','training_case']
        assert record['ensemble_geometry']['foreground_voxels']==60
        assert (output/'technical_receipt.json').is_file()
        arrays=np.load(output/'ensemble_probabilities.npz')['probabilities']
        np.testing.assert_allclose(arrays.sum(axis=0),1)
