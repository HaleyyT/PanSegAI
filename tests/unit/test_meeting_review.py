import copy
import math
import pytest
from pansegai.evaluation.meeting_review import build_mri_review,MRI_FLAGS

@pytest.fixture
def fixture():
    ids=sorted(MRI_FLAGS|{'CASE_A','CASE_B'});folds={k:i%3 for i,k in enumerate(ids)};rows=[]
    for case in ids:
        a={'dice':.8,'recall':.7,'precision':.9,'hd95_mm':4.,'false_positive_ml':2.,'false_negative_ml':3.,'prediction_empty':False}
        rows.append({'case_id':case,'fold':folds[case],'centre':'A','nnunet':a,'totalsegmentator':{**a,'dice':.7,'hd95_mm':6.}})
    return rows,folds

def test_primary_keeps_every_case_and_sensitivity_excludes_only_named_flags(fixture):
    rows,folds=fixture;original=copy.deepcopy(rows);r=build_mri_review(rows,folds)
    assert r['primary']['n']==5 and r['sensitivity_excluding_three_flags']['n']==2
    assert r['excluded_in_sensitivity_only']==sorted(MRI_FLAGS) and rows==original
    assert math.isclose(r['primary']['arms']['nnunet']['iou']['mean'],2/3)
    assert r['primary']['paired_nnunet_minus_totalsegmentator']['hd95_mm']['nnunet_better']==5

@pytest.mark.parametrize('kind',['duplicate','missing','extra','fold'])
def test_membership_and_oof_errors_refused(fixture,kind):
    rows,folds=fixture
    if kind=='duplicate':rows[-1]=copy.deepcopy(rows[0])
    elif kind=='missing':rows.pop()
    elif kind=='extra':rows.append({**rows[-1],'case_id':'LOCKED'})
    else:rows[0]['fold']=9
    with pytest.raises(ValueError):build_mri_review(rows,folds)

def test_undefined_metrics_and_empty_masks_are_retained(fixture):
    rows,folds=fixture;rows[0]['nnunet']['hd95_mm']=float('nan');rows[0]['nnunet']['precision']=None;rows[0]['nnunet']['prediction_empty']=True
    report=build_mri_review(rows,folds);r=report['primary']['arms']['nnunet']
    assert r['hd95_mm']['n_undefined']==1 and r['precision']['n_undefined']==1 and r['empty_predictions']==1
    assert report['primary']['n']==5

def test_missing_flag_set_cannot_silently_change_sensitivity(fixture):
    rows,folds=fixture;case=next(iter(MRI_FLAGS));rows=[r for r in rows if r['case_id']!=case];folds.pop(case)
    with pytest.raises(ValueError,match='three'):build_mri_review(rows,folds)

def test_best_worst_rank_direction_is_metric_specific(fixture):
    rows,folds=fixture;rows[0]['nnunet'].update(dice=.1,hd95_mm=100.)
    r=build_mri_review(rows,folds)['primary']['arms']['nnunet']
    assert r['dice']['worst'][0]['case_id']==rows[0]['case_id']
    assert r['hd95_mm']['worst'][0]['case_id']==rows[0]['case_id']
