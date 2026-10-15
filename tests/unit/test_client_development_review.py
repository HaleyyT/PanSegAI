from pathlib import Path
import csv,json
import pytest
from pansegai.evaluation.client_review import build_development_review,TARGET

def write(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return path

@pytest.fixture
def inputs(tmp_path):
    baseline=[dict(case_id='case1',fold='0',candidate_status='SUCCESS',candidate_dice='.8',candidate_recall='.9',candidate_hd95_mm='3',candidate_false_positive_volume_ml='2')]
    cov=[dict(case_id='case1',tumour_fraction_union='.2',anisotropy='4',unmerged_union_dice='.7',unmerged_primary_dice='.6')]
    manifest=[dict(case_id='case1',role='development',manifest_status='FROZEN',cv_fold='0',target_mapping_version=TARGET)]
    paths=[write(tmp_path/name,rows) for name,rows in zip(['baseline.csv','covariates.csv','manifest.csv'],[baseline,cov,manifest])]
    return paths,baseline,cov,manifest

def build(paths):return build_development_review(baseline_path=paths[0],covariates_path=paths[1],manifest_path=paths[2])

def test_fixed_strata_and_merged_target_are_explicit(inputs):
    paths,*_=inputs;r,rows=build(paths)
    assert r['n_development']==1 and r['strata']['anisotropy_gt3']['metrics']['dice']['mean']==.8
    assert r['historical_same_prediction_target_effect']['union']['mean']==.7
    assert 'causal' in r['scope']

@pytest.mark.parametrize('field,value',[('role','internal_test'),('target_mapping_version','parenchyma'),('manifest_status','DRAFT'),('cv_fold','1')])
def test_non_development_wrong_target_status_and_fold_refused(inputs,field,value):
    paths,base,cov,manifest=inputs;manifest[0][field]=value;write(paths[2],manifest)
    with pytest.raises(ValueError):build(paths)

def test_duplicated_and_missing_records_refused(inputs):
    paths,base,cov,manifest=inputs;write(paths[0],base*2)
    with pytest.raises(ValueError,match='Duplicate'):build(paths)


def test_failed_runs_remain_counted_without_using_stale_metrics(inputs):
    paths,base,cov,manifest=inputs
    base[0]['candidate_status']='FAILED'
    write(paths[0],base)
    report,_=build(paths)
    metric=report['strata']['anisotropy_gt3']['metrics']['dice']
    assert metric['n_expected']==1 and metric['n_undefined']==1
    assert metric['mean'] is None and report['status_counts']=={'FAILED':1}
