"""Exercise the client CLI through real NIfTI IO, scoring and report export."""
import hashlib
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest

from pansegai.cli.main import main, build_parser
import pansegai.cli.demo as cli
from pansegai.inference.backends import BackendResult


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    model = tmp_path/'model'; model.mkdir()
    manifest = tmp_path/'manifest.csv'
    manifest.write_text('case_id,role,cv_fold,image_sha256\n')
    contract = {'target_mapping':{'0':0,'1':1,'2':1}, 'target_mapping_version':'union',
                'frozen_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
                'checkpoint_final_sha256':'fixture', 'fold':2}
    image = tmp_path/'ct.nii.gz'
    reference = tmp_path/'reference.nii.gz'
    data = np.zeros((8,9,10),np.int16); data[2:5,3:6,4:7]=100
    nib.save(nib.Nifti1Image(data,np.diag([2.,2.,2.,1.])), image)
    labels = (data>0).astype(np.uint8); labels[3,4,5]=2
    nib.save(nib.Nifti1Image(labels,np.diag([2.,2.,2.,1.])), reference)
    seen = []
    class Backend:
        def __init__(self,*a,**kw): self.settings=kw
        def _load_contract(self): return contract,model,model/'checkpoint_final.pth'
        def predict(self, image, *, device):
            seen.append((device,self.settings))
            return BackendResult(nib.Nifti1Image((np.asanyarray(image.dataobj)>0).astype(np.uint8),image.affine),
                                 {'name':'fixture','test_time_augmentation_enabled':not self.settings['disable_tta']})
    monkeypatch.setattr(cli,'NNUNetV2Backend',Backend)
    return model,manifest,image,reference,seen,contract


def flags(bundle, output):
    model,manifest,image,*_ = bundle
    return ['demo','--model-bundle',str(model),'--protocol-manifest',str(manifest),
            '--input',str(image),'--output-dir',str(output),'--case-id','scan','--json']


def test_defaults_are_cpu_and_no_augmentation():
    args=build_parser().parse_args(['demo'])
    assert args.device=='cpu' and args.tta=='off'


def test_reference_free_cli_publishes_real_measurements(bundle,tmp_path,capsys):
    output=tmp_path/'run'
    assert main(flags(bundle,output))==0
    data=json.loads(capsys.readouterr().out)
    assert data['device']=='cpu' and data['target_mapping']=={'0':0,'1':1,'2':1}
    assert data['metrics']['predicted_foreground_voxels']==27
    assert data['metrics']['prediction_volume_ml']==pytest.approx(.216)
    assert 'dice' not in data['metrics']
    metadata=json.loads((output/'prediction.json').read_text())
    assert metadata['output']['mask_path']==str(output/'prediction.nii.gz')
    report=json.loads((output/'report/demo_manifest.json').read_text())
    assert report['run_metadata']['upload_context']['mode']=='general'
    assert not list(output.glob('.working-*'))
    assert bundle[4][0][0]=='cpu'
    assert main(['inspect',str(output)])==0
    assert 'Not evaluated' in capsys.readouterr().out


def test_raw_reference_is_merged_and_comparisons_are_printed(bundle,tmp_path,capsys):
    output=tmp_path/'reference-run'
    before=bundle[3].read_bytes()
    assert main(flags(bundle,output)+['--reference',str(bundle[3]),'--tta','on'])==0
    data=json.loads(capsys.readouterr().out)
    assert data['metrics']['dice']==1
    assert data['metrics']['recall']==1
    assert bundle[3].read_bytes()==before
    assert bundle[4][0][1]['disable_tta'] is False


def test_existing_output_is_never_replaced(bundle,tmp_path):
    output=tmp_path/'existing'; output.mkdir(); marker=output/'keep'; marker.write_text('evidence')
    assert main(flags(bundle,output))==2
    assert marker.read_text()=='evidence' and bundle[4]==[]


def test_bad_reference_fails_before_model_and_cleans_new_directory(bundle,tmp_path):
    reference=tmp_path/'bad.nii.gz'
    nib.save(nib.Nifti1Image(np.zeros((2,2,2),np.uint8),np.eye(4)),reference)
    output=tmp_path/'bad-run'
    assert main(flags(bundle,output)+['--reference',str(reference)])==2
    assert not output.exists() and not bundle[4]


def test_interrupt_stops_cli_and_leaves_no_completed_output(bundle,tmp_path,monkeypatch):
    def stop(*a,**kw): raise KeyboardInterrupt
    monkeypatch.setattr(cli,'run_inference',stop)
    output=tmp_path/'cancelled'
    assert main(flags(bundle,output))==130
    assert not output.exists()


def test_config_paths_are_relative_to_config_file(bundle,tmp_path):
    config=tmp_path/'pansegai.json'
    config.write_text(json.dumps({'schema_version':1,'model_bundle':'model','protocol_manifest':'manifest.csv'}))
    args=build_parser().parse_args(['doctor','--config',str(config)])
    assert cli.model_paths(args)==[bundle[0],bundle[1]]


def test_old_target_rejected(bundle,tmp_path):
    bundle[5]['target_mapping']['2']=0
    assert main(flags(bundle,tmp_path/'old'))==2
    assert bundle[4]==[]


def test_configure_preserves_existing_config(bundle,tmp_path):
    path=tmp_path/'settings.json'
    args=['configure','--model-bundle',str(bundle[0]),'--protocol-manifest',str(bundle[1]),'--config',str(path)]
    assert main(args)==0
    original=path.read_text()
    assert main(args)==1
    assert path.read_text()==original


def test_interactive_json_rejected_before_prompt(bundle,tmp_path):
    assert main(flags(bundle,tmp_path/"no-prompt")+["--interactive"])==2
    assert not (tmp_path/"no-prompt").exists()
