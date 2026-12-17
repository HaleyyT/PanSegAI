"""Synthetic metadata/geometry edge cases; never read clinical source data."""
from io import BytesIO
import json
from types import SimpleNamespace
import zipfile
import nibabel as nib
import numpy as np
import pytest

from pansegai.data import mri_audit as audit, mri_independent_qc as qc
from pansegai.data.duplicate_policy import validate_duplicate_primary_policy
from pansegai.data.subgroup_support import _matches, validate_subgroup_definitions, subgroup_support_diagnostics
from pansegai.evaluation import generalisation, comparison, metrics


def test_audit_helpers_and_invalid_geometry():
    assert audit.nifti_stem('folder/A.nii')=='A'
    assert audit.nifti_stem('plain')=='plain'
    assert audit.sha256_stream(BytesIO(b'abc'))==qc.sha256_bytes(b'abc')
    assert audit.affine_digest(np.eye(4))==audit.affine_digest(np.eye(4).copy())
    fake=SimpleNamespace(shape=(2,3,4,1),affine=np.zeros((4,4)))
    other=SimpleNamespace(shape=(3,3,4),affine=np.eye(4))
    assert set(audit.geometry_issues(fake,other))=={'not_3d','shape_mismatch','affine_mismatch','invalid_spacing'}
    assert audit.mask_morphology(np.zeros((3,3,3)))['component_count']==0
    assert audit.technical_disposition(['metadata_unmatched'],[])=='INVESTIGATE'
    assert audit.technical_disposition(['not_3d'],[])=='INELIGIBLE_PRIMARY'
    assert audit.technical_disposition([],['flag'])=='ELIGIBLE_WITH_FLAG'
    assert audit.technical_disposition([],[])=='ELIGIBLE'
    assert audit.included_mapping({'A':'Not included','B':'case.nii.gz'})['case'].source_filename=='B'
    with pytest.raises(ValueError,match='duplicate'):audit.included_mapping({'A':'case.nii','B':'case.nii.gz'})
    assert audit.duplicate_groups([{'case_id':'a','h':'same'},{'case_id':'b','h':'same'},{'case_id':'c'}],'h','D')[0]['case_ids']==['a','b']
    assert audit.distribution([float('nan')])['mean'] is None
    assert audit.distribution([1,3])['mean']==2
    assert audit.centre_counts([{}, {'centre':''}])=={'UNKNOWN':2}
    assert audit.orientation(np.eye(4))==['R','A','S']
    _,issues=audit.validate_labels(np.array([np.nan,.2,2]))
    assert 'nonfinite_mask_values' in issues and 'noninteger_mask_values' in issues
    pairs,diag=audit.pair_archive_members(['__MACOSX/A.nii','._B.nii','ignore.txt','x/other/C.nii','x/imagesTr/A_0000.nii','x/labelsTr/B.nii'])
    assert not pairs and diag['missing_masks']==['A'] and diag['missing_images']==['B']


def test_independent_policy_metadata_and_pairing(tmp_path):
    path=tmp_path/'policy.json'
    path.write_text(json.dumps({'geometry_policy_version':'synthetic','status':'APPROVED','tolerances':dict(max_spacing_diff_mm=.01,max_origin_diff_mm=.01,max_direction_diff=.01,max_corner_displacement_mm=.01)}))
    assert qc.GeometryPolicy.from_json(path).version=='synthetic'
    assert qc.source_join_key('abc-0003.nii.gz')=='ABC:3'
    assert qc.source_join_key('unmatched')=='UNMATCHED'
    assert qc.metadata_value(None)=='UNKNOWN' and qc.metadata_value('NA')=='UNKNOWN'
    assert qc.metadata_value('known')=='known'
    assert qc.normalized_primary_disposition('ELIGIBLE')=='RESOLVED'
    assert qc.normalized_primary_disposition('bad')=='UNKNOWN'
    assert qc.dice(np.zeros(3),np.zeros(3))==1
    assert qc.dice(np.ones(3),np.zeros(3))==0
    pairs,diag=qc.pair_members(['__MACOSX/A.nii','._B.nii','ignore.txt','x/other/C.nii','x/imagesTr/A_0000.nii','x/labelsTr/B.nii'])
    assert not pairs and diag['missing_images']==['B']
    policy=qc.GeometryPolicy.from_json(path)
    # Invalid affines cannot be constructed as a valid NIfTI; use a header-bearing
    # image stand-in solely for this defensive numerical branch.
    original=nib.Nifti1Image(np.zeros((3,3,3)),np.eye(4))
    fake=SimpleNamespace(shape=original.shape,affine=np.zeros((4,4)),header=original.header)
    assert not qc.geometry_evidence(fake,original,policy)['geometry_ok']


@pytest.mark.parametrize('empty', [False,True])
def test_xlsx_reader_handles_sparse_inline_shared_and_numeric_cells(tmp_path,empty):
    path=tmp_path/'metadata.xlsx'
    ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('xl/workbook.xml',f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="first" r:id="rId1"/></sheets></workbook>')
        archive.writestr('xl/_rels/workbook.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        archive.writestr('xl/sharedStrings.xml',f'<sst xmlns="{ns}"><si><t>case</t></si><si><t>ABC</t></si></sst>')
        body='' if empty else '<row><c r="A1" t="s"><v>0</v></c><c r="B1" t="inlineStr"><is><t>score</t></is></c><c r="C1" t="inlineStr"><is><t>blank</t></is></c></row><row><c r="A2" t="s"><v>1</v></c><c r="B2"><v>1.5</v></c><c r="C2"/></row><row><c r="A3" t="inlineStr"><is><t>DEF</t></is></c><c r="B3"><v>2</v></c></row><row><c r="A4"/></row>'
        archive.writestr('xl/worksheets/sheet1.xml',f'<worksheet xmlns="{ns}"><sheetData>{body}</sheetData></worksheet>')
    result=qc.read_first_xlsx_sheet(path)
    assert result==([] if empty else [{'case':'ABC','score':1.5,'blank':None},{'case':'DEF','score':2,'blank':None}])


@pytest.mark.parametrize('change', ['status','group','cases','raw','partition','evidence','approved','approval','rationale','sensitivity','selected','quality','pending'])
def test_duplicate_policy_invalid_contract_matrix(change):
    value={'status':'APPROVED','duplicate_image_group_id':'MSD_DUP_001','case_ids':['pancreas_290','pancreas_291'],'raw_data_policy':'IMMUTABLE','partition_invariant':True,'evidence_reference':'synthetic','approved_primary_policy':'KEEP_ONE_PRIMARY','approval':{'date':'2026-10-29','reviewers':['reviewer']},'rationale':'prospective','sensitivity_plan':{'status':'PLANNED'},'keep_one_selection':{'selected_case':'pancreas_290','source_or_annotation_quality_evidence':'synthetic'}}
    fields={'status':'status','group':'duplicate_image_group_id','cases':'case_ids','raw':'raw_data_policy','partition':'partition_invariant','evidence':'evidence_reference','approved':'approved_primary_policy','approval':'approval','rationale':'rationale','sensitivity':'sensitivity_plan'}
    if change in fields:value[fields[change]]=[] if change=='cases' else {} if change in {'approval','sensitivity'} else ''
    elif change=='selected':value['keep_one_selection']['selected_case']='other'
    elif change=='quality':value['keep_one_selection']['source_or_annotation_quality_evidence']=''
    else:value['status']='PENDING_TEAM_APPROVAL'
    assert validate_duplicate_primary_policy(value)


def test_subgroup_and_metric_invalid_inputs_are_explicit():
    assert validate_subgroup_definitions({'definitions':[None,{},{}]})
    with pytest.raises(ValueError):_matches({'case_id':'synthetic'}, {'operator':'>','field':'missing','threshold':0})
    with pytest.raises(ValueError):_matches({}, {'operator':'==','field':'x','threshold':0})
    with pytest.raises(ValueError):subgroup_support_diagnostics([],{},locked_test_fraction=.2,seed=1)
    with pytest.raises(ValueError):generalisation.performance_deterioration(.8,.7,'unknown')
    with pytest.raises(ValueError):generalisation.per_case_deteriorations([1],[],'dice')
    assert generalisation.per_case_deteriorations([.8],[.6],'dice')==pytest.approx([.2])
    assert generalisation.performance_deterioration(1,2,'hd95')==1
    zero=np.zeros((2,2,2));one=np.ones((2,2,2))
    assert generalisation.dice_per_case(zero,zero)==1
    assert generalisation.hd95_mm(zero,one,(1,1,1))==float('inf')
    assert generalisation.hd95_mm(one,one,(1,1,1))==0
    for a,b,spacing in [(zero,one[:1],(1,1,1)),(zero[0],zero[0],(1,1,1)),(zero,zero,(0,1,1))]:
        with pytest.raises(ValueError):metrics.false_positive_volume_mm3(a,b,spacing)
    with pytest.raises(ValueError):comparison.paired_comparison([],[],'bad')
    rows=[{'case_id':'a','dice':.5}]
    with pytest.raises(ValueError):comparison.paired_comparison(rows*2,rows,'dice')
    result=comparison.paired_comparison(rows+[{'case_id':'b','dice':None}],[{'case_id':'b','dice':1}], 'dice',bootstrap_resamples=10)
    assert result['excluded_reason_counts']=={'UNMATCHED_CASE':1,'UNDEFINED_METRIC':1}
