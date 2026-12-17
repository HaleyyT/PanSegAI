"""Portable report contract: complete slices, geometry, provenance and no network."""
import base64
from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path
import re
import shutil

import nibabel as nib
import numpy as np
from PIL import Image
import pytest

from pansegai.cli.main import main
from pansegai.visualization import offline_report as report
from pansegai.visualization import surface


def payload(page, name):
    return json.loads(re.search(r'<script id="'+name+r'" type="application/json">(.*?)</script>',page,re.S)[1])


@pytest.fixture
def volumes(tmp_path):
    affine=np.array([[-2,0,0,15],[0,3,0,-20],[0,0,4,50],[0,0,0,1.]])
    data=np.arange(120,dtype=np.float32).reshape(4,5,6)-50
    pred=np.zeros(data.shape,dtype=np.uint8);pred[1:3,2:4,2:5]=1
    ref=np.roll(pred,1,axis=0)
    paths=[]
    for name,value in [('scan',data),('prediction',pred),('reference',ref)]:
        image=nib.Nifti1Image(value,affine);image.header.set_xyzt_units('mm')
        path=tmp_path/(name+'.nii.gz');nib.save(image,path);paths.append(path)
    return paths


@pytest.mark.parametrize('modality',['CT','MRI_T2'])
def test_cli_exports_all_slices_with_canonical_alignment_and_inline_3d(volumes,tmp_path,modality):
    scan,mask,reference=volumes;before=[p.read_bytes() for p in volumes];out=tmp_path/'review.html'
    assert main(['report','--image',str(scan),'--mask',str(mask),'--reference',str(reference),'--modality',modality,'--output',str(out),'--title','Review → </script><img src=x>'])==0
    page=out.read_text(encoding='utf-8');data=payload(page,'slice-data');mesh=payload(page,'surface-data')
    assert data['manifest']['count']==6 and len(data['frames'])==6
    assert data['manifest']['display_aspect']==pytest.approx(4*2/(5*3))
    canonical=nib.as_closest_canonical(nib.load(mask));expected=np.rot90(np.asarray(canonical.dataobj)[:,:,3]>0)
    overlay=np.asarray(Image.open(BytesIO(base64.b64decode(data['frames'][3]['prediction'].split(',')[1]))))
    np.testing.assert_array_equal(overlay[:,:,3]>0,expected)
    gray=np.asarray(Image.open(BytesIO(base64.b64decode(data['frames'][3]['scan'].split(',')[1]))))
    assert gray.shape==expected.shape
    assert mesh['mask_sha256']==report._digest(mask) and mesh['coordinate_system']=='RAS'
    assert 'connect-src &#' not in page and "connect-src 'none'" in page
    assert 'Review → &lt;/script&gt;&lt;img src=x&gt;' in page
    assert '<img src=x>' not in page and 'Original geometry and run evidence' in page
    assert 'Predicted volume: 0.29 mL' in page
    assert all(p.read_bytes()==original for p,original in zip(volumes,before))
    # Copying only the HTML retains every data URL; no sidecar path is referenced.
    moved=tmp_path/'separate';moved.mkdir();shutil.copyfile(out,moved/'only.html')
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for key,value in attrs:
                if key in {'src','href'}:assert value.startswith('data:') or value.startswith('#'),value
    Links().feed((moved/'only.html').read_text(encoding='utf-8'))
    assert main(['report','--image',str(scan),'--mask',str(mask),'--modality',modality,'--output',str(out)])==2
    assert out.read_text(encoding='utf-8')==page


def test_metadata_binds_scan_mask_and_modality(volumes,tmp_path):
    scan,mask,_=volumes;out=tmp_path/'review.html';metadata=tmp_path/'run.json'
    value={'modality':'MRI_T2','input':{'sha256':report._digest(scan)},'output':{'sha256':report._digest(mask)},'backend':{'members':[{'fold':1,'checkpoint_sha256':'a'*64}]}}
    metadata.write_text(json.dumps(value))
    report.export_offline_report(scan,mask,out,metadata_path=metadata)
    assert payload(out.read_text(),'slice-data')['manifest']['modality']=='MRI_T2'
    assert 'a'*64 in out.read_text()
    with pytest.raises(ValueError,match='conflicts'):report.export_offline_report(scan,mask,tmp_path/'wrong.html',metadata_path=metadata,modality='CT')
    value['output']['sha256']='a'*64;metadata.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='hashes differ'):report.export_offline_report(scan,mask,tmp_path/'wrong.html',metadata_path=metadata)
    assert not (tmp_path/'wrong.html').exists()


@pytest.mark.parametrize('problem',['modality','affine','fraction','4d','nan','size'])
def test_invalid_inputs_never_publish_report(volumes,tmp_path,problem,monkeypatch):
    scan,mask,_=volumes;image=nib.load(mask);out=tmp_path/'bad.html';modality='CT'
    if problem=='modality':modality=None
    if problem=='affine':nib.save(nib.Nifti1Image(np.zeros(image.shape,dtype=np.uint8),np.diag([1,1,9,1])),mask)
    if problem=='fraction':nib.save(nib.Nifti1Image(np.full(image.shape,.5),image.affine),mask)
    if problem=='4d':nib.save(nib.Nifti1Image(np.zeros((*image.shape,2)),image.affine),mask)
    if problem=='nan':nib.save(nib.Nifti1Image(np.full(image.shape,np.nan),image.affine),mask)
    if problem=='size':monkeypatch.setattr(report,'MAX_INLINE_BYTES',1)
    with pytest.raises(ValueError):report.export_offline_report(scan,mask,out,modality=modality)
    assert not out.exists()


def test_unavailable_3d_keeps_complete_slices(volumes,tmp_path,monkeypatch):
    monkeypatch.setattr(surface,'MAX_TRIANGLES',1)
    scan,mask,_=volumes;out=tmp_path/'review.html'
    report.export_offline_report(scan,mask,out,modality='CT')
    page=out.read_text();assert '3D view unavailable' in page
    assert len(payload(page,'slice-data')['frames'])==6
    assert 'id="surface-data"' not in page


def test_empty_prediction_and_unknown_units_are_not_fabricated(volumes,tmp_path):
    scan,mask,_=volumes;image=nib.load(mask)
    nib.save(nib.Nifti1Image(np.zeros(image.shape,dtype=np.uint8),image.affine),mask)
    image=nib.load(scan);image.header.set_xyzt_units('unknown');nib.save(image,scan)
    out=tmp_path/'review.html';report.export_offline_report(scan,mask,out,modality='CT')
    page=out.read_text();assert payload(page,'surface-data')['foreground_voxels']==0
    assert 'accuracy not evaluated' in page and 'spatial units unspecified' in page


def test_corrupt_volume_is_a_clear_cli_error(volumes,tmp_path,capsys):
    scan,mask,_=volumes;scan.write_bytes(b'not a NIfTI');out=tmp_path/'review.html'
    assert main(['report','--image',str(scan),'--mask',str(mask),'--modality','CT','--output',str(out)])==2
    assert 'Could not read report volume' in capsys.readouterr().err
    assert not out.exists()


def test_conflicting_units_are_rejected(volumes,tmp_path):
    scan,mask,_=volumes;image=nib.load(mask);image.header.set_xyzt_units('meter');nib.save(image,mask)
    with pytest.raises(ValueError,match='units conflict'):
        report.export_offline_report(scan,mask,tmp_path/'bad.html',modality='CT')


def test_failed_combined_export_does_not_leave_a_static_success_page(volumes,tmp_path,monkeypatch):
    from pansegai.inference.demo import render_demo_views
    monkeypatch.setattr(report,'MAX_INLINE_BYTES',1)
    scan,mask,_=volumes;folder=tmp_path/'report'
    with pytest.raises(ValueError,match='size limit'):
        render_demo_views(image_path=scan,prediction_path=mask,output_dir=folder,title='test',target_name='pancreas',label_names={1:'pancreas'},offline_navigation=True)
    assert not (folder/'index.html').exists()


def test_report_metrics_match_shared_scorer_and_empty_reference_status(volumes,tmp_path):
    from pansegai.inference.demo import live_binary_metrics
    scan,mask,reference=volumes;out=tmp_path/'scored.html'
    expected=live_binary_metrics(mask,reference)
    report.export_offline_report(scan,mask,out,reference_path=reference,modality='CT')
    evidence=payload(out.read_text(),'report-evidence')
    for metric in ['dice','iou','precision','recall','hd95_mm']:
        assert evidence['comparison_metrics'][metric]==pytest.approx(expected[metric])
    assert 'Measurements and comparison' in out.read_text()
    missing=tmp_path/'no-reference.html';report.export_offline_report(scan,mask,missing,modality='CT')
    assert payload(missing.read_text(),'report-evidence')['comparison_metrics'] is None
    assert 'Accuracy is not evaluated because no reference was supplied' in missing.read_text()


def test_unknown_units_keep_overlap_scores_but_do_not_claim_mm(volumes,tmp_path):
    scan,mask,reference=volumes
    for path in volumes:
        image=nib.load(path);image.header.set_xyzt_units('unknown');nib.save(image,path)
    out=tmp_path/'unknown.html';report.export_offline_report(scan,mask,out,reference_path=reference,modality='CT')
    metrics=payload(out.read_text(),'report-evidence')['comparison_metrics']
    assert metrics['dice'] is not None and metrics['hd95_mm'] is None
    assert metrics['prediction_volume_ml'] is None


@pytest.mark.parametrize('unit,factor',[('meter',1000.),('micron',.001)])
def test_report_metrics_convert_declared_physical_units(volumes,tmp_path,unit,factor):
    from pansegai.inference.demo import live_binary_metrics
    scan,mask,reference=volumes;expected=live_binary_metrics(mask,reference)
    for path in volumes:
        image=nib.load(path);image.header.set_xyzt_units(unit);nib.save(image,path)
    out=tmp_path/'converted.html';report.export_offline_report(scan,mask,out,reference_path=reference,modality='CT')
    metrics=payload(out.read_text(),'report-evidence')['comparison_metrics']
    assert metrics['dice']==pytest.approx(expected['dice'])
    assert metrics['hd95_mm']==pytest.approx(expected['hd95_mm']*factor)
    assert metrics['prediction_volume_ml']==pytest.approx(expected['prediction_volume_ml']*factor**3)


def test_mri_report_rejects_ct_label_two(volumes,tmp_path):
    scan,mask,reference=volumes;image=nib.load(reference)
    nib.save(nib.Nifti1Image(np.asarray(image.dataobj)*2,image.affine,image.header),reference)
    with pytest.raises(ValueError,match='finite labels'):
        report.export_offline_report(scan,mask,tmp_path/'invalid.html',reference_path=reference,modality='MRI_T2')
