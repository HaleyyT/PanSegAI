"""Negative contracts for split safety and evidence provenance, not new cohort decisions."""
import copy
import csv
import json
from pathlib import Path
import pytest
from pansegai.data import splits, primary_cohort as primary
from pansegai.experiments import run_registry, protocol_review, mri_strategy, ct_roles

ROOT=Path(__file__).resolve().parents[1]


def csv_rows(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


@pytest.mark.parametrize('field,value', [('dataset','external'),('modality','MRI'),('manifest_status','FROZEN'),('source_hash',''),('target_mapping_version',''),('role','other'),('cv_fold',''),('cv_fold','9'),('split_unit_id','')])
def test_provisional_manifest_drift_fails(field,value):
    row={'case_id':'case','dataset':'MSD_Task07','modality':'CT','manifest_status':'PROVISIONAL','source_hash':'hash','target_mapping_version':'v1','role':'development','cv_fold':'0','split_unit_id':'CASE::case'}
    row[field]=value
    with pytest.raises(ValueError):splits.validate_provisional_manifest([row])


def test_split_invalid_input_and_serialization(tmp_path):
    for rows in [[],[{'case_id':'case'}],[{'case_id':'a'},{'case_id':'a'}]]:
        with pytest.raises(ValueError):splits.validate_case_records(rows)
    with pytest.raises(ValueError):splits._number('x','field','case')
    with pytest.raises(ValueError):splits.build_provisional_manifest([],locked_test_fraction=0)
    with pytest.raises(ValueError):splits.build_provisional_manifest([],target_mapping_version='')
    with pytest.raises(ValueError):splits._assign_development_folds({}, {}, [],1,1)
    row={'case_id':'case','dataset':'MSD_Task07','modality':'CT','domain':'synthetic','source_hash':'hash','tumour_voxels':1,'anisotropy':2,'foreground_volume_cm3':2}
    manifest=splits.build_provisional_manifest([row],locked_test_fraction=.2)
    with pytest.raises(ValueError):splits.validate_provisional_manifest(manifest,expected_case_ids={'missing'})
    locked={**manifest[0],'role':'internal_test','cv_fold':'0'}
    with pytest.raises(ValueError):splits.validate_provisional_manifest([locked])
    leakage=[manifest[0],{**manifest[0],'case_id':'other','cv_fold':'1'}]
    with pytest.raises(ValueError,match='Leakage'):splits.validate_provisional_manifest(leakage)
    out=tmp_path/'manifest.csv';js=tmp_path/'manifest.json';diag=tmp_path/'diag.json'
    splits.write_manifest(manifest,out,js,diag)
    assert json.loads(js.read_text())==manifest and json.loads(diag.read_text())['leakage_checks']=='PASS'
    splits.assert_no_split_leakage(manifest)


@pytest.fixture
def cohort():
    folder=ROOT/'reports/data_audit/msd_task07'
    metadata=csv_rows(folder/'case_metadata.csv');qc=csv_rows(folder/'qc_manual_review.csv')
    policy=json.loads((ROOT/'configs/data/msd_duplicate_primary_policy_v1.json').read_text())
    targets=json.loads((ROOT/'configs/labels/pansegai_targets.json').read_text())
    return metadata,qc,policy,targets


@pytest.mark.parametrize('kind',['json','flags','policy','primary-policy','target','mapping','approval','count','duplicate-pair','unknown-qc','qc-type','qc-status','qc-notes'])
def test_primary_eligibility_failure_matrix(cohort,kind):
    metadata,qc,policy,targets=copy.deepcopy(cohort)
    if kind in {'json','flags'}:
        with pytest.raises(ValueError):primary._parse_flags('{' if kind=='json' else '{}')
        return
    if kind=='policy':policy['status']='bad'
    elif kind=='primary-policy':policy['approved_primary_policy']='GROUP_BOTH'
    elif kind=='target':targets['primary_target']='other'
    elif kind=='mapping':targets['targets'][primary.PRIMARY_TARGET_VERSION]['mapping']={}
    elif kind=='approval':targets['targets'][primary.PRIMARY_TARGET_VERSION]['status']='PENDING'
    elif kind=='count':metadata.pop()
    elif kind=='duplicate-pair':
        next(r for r in metadata if r['case_id']=='pancreas_290')['case_id']='synthetic_replacement'
    elif kind=='unknown-qc':qc.append({**qc[0],'case_id':'unknown'})
    elif kind=='qc-type':qc[0]['flag_type']='wrong'
    elif kind=='qc-status':qc[0]['manual_review_status']='PENDING'
    else:qc[0]['manual_notes']=''
    with pytest.raises(ValueError):primary.build_primary_eligibility(metadata,qc,policy,targets)


@pytest.mark.parametrize('field,value',[('dataset','external'),('split_unit_id','wrong'),('target_mapping_version','wrong'),('manifest_status','FROZEN'),('role','external'),('cv_fold','9'),('image_sha256','')])
def test_candidate_manifest_drift(cohort,field,value):
    metadata,qc,policy,targets=cohort
    eligibility=primary.build_primary_eligibility(metadata,qc,policy,targets)
    manifest,_=primary.build_split_candidate(eligibility,metadata)
    next(r for r in manifest if r['role']=='development')[field]=value
    with pytest.raises(ValueError):primary.validate_split_candidate(manifest)


def test_governance_records_reject_incomplete_or_unapproved_claims():
    assert run_registry.validate_run_registry([{'run_id':'same','status':'EXPLORATORY'}]*2)
    assert run_registry.validate_run_registry([{}, {'run_id':'formal','status':'FORMAL_DEVELOPMENT_OOF','purpose':'training','prediction_path':'data/raw/case'}])
    assert run_registry.validate_deviation_log([{}, {'deviation_id':'same','status':'OPEN','locked_data_exposed':'YES'}]*2)
    assert protocol_review.validate_protocol_review({})
    gates={key:{'status':'invalid','evidence_reference':''} for key in protocol_review.REQUIRED_GATES}
    for outcome in ['PASS_WITH_ACTIONS','BLOCKED']:
        assert protocol_review.validate_protocol_review({'review_outcome':outcome,'independent_reviewer':{},'gates':gates})
    assert mri_strategy.validate_mri_experiment_strategy({})
    assert mri_strategy.validate_mri_experiment_strategy({'mri_experiment':{},'shared_rules':{}})
    assert ct_roles.validate_ct_experiment_roles({})
    cfg={'cohorts':[{'dataset':'MSD_Task07','modality':'CT','provenance':{}},{'dataset':'MSD_Task07','modality':'CT','provenance':None}], 'out_of_scope_modalities':[{'modality':'MRI','role':'wrong'}]}
    assert ct_roles.validate_ct_experiment_roles(cfg)
