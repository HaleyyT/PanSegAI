"""Paired evidence failure/undefined branches retain correct denominators."""
import json
from pathlib import Path
import pytest
from test_client_development_review import inputs,write
from pansegai.evaluation.client_review import build_development_review, TARGET
from pansegai.evaluation.acceptance import digest


@pytest.mark.parametrize('kind',[None,'failed','target','duplicates','version','binding','artifact','role'])
def test_paired_comparator_evidence_matrix(inputs,tmp_path,kind):
    paths,baseline,covariates,manifest=inputs
    root=tmp_path/'comparator';root.mkdir()
    binding={'plan':{'target_mapping_version':TARGET,'status':'FROZEN_BY_OPERATOR','package_version':'2.18.0','task':'total','training_exposure':'UNKNOWN'},'inputs':[{'case_id':'case1'}],'runtime':{'weight_assets':['synthetic']}}
    if kind=='target':binding['plan']['target_mapping_version']='wrong'
    elif kind=='duplicates':binding['inputs']*=2
    elif kind=='version':binding['plan']['package_version']='wrong'
    path=root/'run_binding.json';path.write_text(json.dumps(binding))
    case=root/'case1';case.mkdir();asset=case/'mask.txt';asset.write_text('synthetic')
    record={'case_id':'case1','binding_sha256':digest(path),'status':'FAILED' if kind=='failed' else 'SUCCESS','artifacts':{'mask.txt':digest(asset)},'metrics':{'role':'development','cv_fold':0,'dice':.7,'recall':.8,'hd95_mm':4,'false_positive_volume_ml':3}}
    if kind=='binding':record['binding_sha256']='changed'
    elif kind=='artifact':record['artifacts']['mask.txt']='changed'
    elif kind=='role':record['metrics']['role']='external'
    (case/'case.json').write_text(json.dumps(record))
    kwargs=dict(baseline_path=paths[0],covariates_path=paths[1],manifest_path=paths[2],totalseg_root=root)
    if kind not in {None,'failed'}:
        with pytest.raises(ValueError):build_development_review(**kwargs)
    else:
        report,rows=build_development_review(**kwargs)
        paired=report['totalsegmentator_paired']
        assert paired['n_expected']==1
        metric=paired['metrics']['dice']['paired_delta_TS_minus_nnunet']
        assert metric['mean']==(pytest.approx(-.1) if kind is None else None)
        assert metric['n_undefined']==(1 if kind=='failed' else 0)
