"""CPU regression tests; these do not substitute for the remote CUDA smoke."""
import csv
import gzip
import inspect
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="Install the nnunet extra for CPU experiment-runtime tests")
pytest.importorskip("nnunetv2", reason="Install the nnunet extra for pinned trainer tests")

from scripts import ct_resolution_runtime as runtime
from scripts.build_ct_resolution_notebook import build


@pytest.fixture
def notebook_project(tmp_path, monkeypatch):
    import scripts.build_ct_resolution_notebook as builder
    project = tmp_path / 'notebook-project'
    (project / 'scripts').mkdir(parents=True); (project / 'notebooks').mkdir()
    source = Path(__file__).resolve().parents[1] / 'scripts/ct_resolution_runtime.py'
    (project / 'scripts/ct_resolution_runtime.py').write_bytes(source.read_bytes())
    monkeypatch.setattr(builder, 'ROOT', project)
    return project


def policy():
    return runtime.derive_policy([[1,.8,.8],[3,.8,.8],[5,.8,.8]], [2.5,.8,.8], ["a","b","c"])


@pytest.mark.parametrize("axis",[0,1,2])
def test_degradation_preserves_grid_dtype_and_other_tensors(axis):
    shape=[1,16,16,16]
    image=torch.arange(np.prod(shape),dtype=torch.float32).reshape(shape)
    label=(image % 3).to(torch.int16); previous=label.clone()
    result=runtime.degrade_image(image,axis,2.5,1.,3.75)
    assert result.shape==image.shape and result.dtype==image.dtype
    assert torch.isfinite(result).all() and torch.equal(label,previous)
    assert not torch.equal(result,image)


def test_constant_image_and_identity_are_preserved():
    image=torch.ones(1,20,8,8)
    assert torch.allclose(runtime.degrade_image(image,0,2.5,1,3.75),image)
    assert runtime.degrade_image(image,0,2.5,5,3.75) is image


def test_high_frequency_information_reduced_not_shifted():
    image=torch.tensor([(-1.)**i for i in range(40)]).reshape(1,40,1,1).expand(1,40,8,8).clone()
    result=runtime.degrade_image(image,0,2.5,1,3.75)
    assert result[:,3:-3].std() < image[:,3:-3].std()*.6


@pytest.mark.parametrize("kwargs",[{"axis":3},{"grid_mm":0},{"source_mm":float("nan")},{"effective_mm":4}])
def test_invalid_degradation_fails_closed(kwargs):
    arguments=dict(axis=0,grid_mm=2.5,source_mm=1,effective_mm=3.75)
    arguments.update(kwargs)
    with pytest.raises(ValueError): runtime.degrade_image(torch.zeros(1,12,8,8),**arguments)


def test_spacing_permutation_and_training_only_bound():
    assert runtime.source_spacing({"spacing":[.8,5,.9]},[1,2,0]).tolist()==[5,.9,.8]
    p=policy()
    assert p["maximum_effective_spacing_mm"]==3.75 and p["eligible_training_cases"]==2
    assert p["training_case_ids"]==["a","b","c"]
    with pytest.raises(ValueError): runtime.derive_policy([[1,1,1]],[1,1,1],["a"])


def test_missing_or_held_out_context_rejected():
    transform=runtime.SourceAwareResolutionTransform(policy())
    runtime.CASE_CONTEXT.value=None
    with pytest.raises(ValueError): transform(image=torch.zeros(1,20,8,8))
    runtime.CASE_CONTEXT.value=("held_out",np.array([1,.8,.8]))
    with pytest.raises(ValueError): transform(image=torch.zeros(1,20,8,8))


def test_transform_keeps_label_object_and_logs_application(tmp_path,monkeypatch):
    p=policy();p["probability"]=1
    transform=runtime.SourceAwareResolutionTransform(p)
    runtime.CASE_CONTEXT.value=("a",np.array([1,.8,.8]));runtime.CASE_CONTEXT.logged=0
    monkeypatch.setenv("PANSEGAI_CT_AUGMENT_AUDIT",str(tmp_path))
    image=torch.randn(1,40,16,16);label=torch.randint(0,2,image.shape,dtype=torch.int16);before=label.clone()
    result=transform(image=image,segmentation=label)
    assert result["segmentation"] is label and torch.equal(label,before)
    assert not torch.equal(result["image"],image)
    assert len(list(tmp_path.glob("*.jsonl")))==1


def test_already_coarse_case_not_degraded(tmp_path,monkeypatch):
    p=policy();p["probability"]=1
    runtime.CASE_CONTEXT.value=("c",np.array([5,.8,.8]))
    image=torch.randn(1,20,8,8)
    assert runtime.SourceAwareResolutionTransform(p)(image=image)["image"] is image


class FakeDataset:
    identifiers=["a"]
    def load_case(self,case): return (None,None,None,{"spacing":[1,2,3]})


def test_dataset_context_overwritten_and_spawn_picklable():
    wrapper=runtime.SpacingAwareDataset(FakeDataset(),[2,1,0])
    wrapper=pickle.loads(pickle.dumps(wrapper))
    wrapper.load_case("a")
    assert wrapper.identifiers==["a"]
    assert runtime.CASE_CONTEXT.value[0]=="a" and runtime.CASE_CONTEXT.value[1].tolist()==[3,2,1]


def test_real_blosc2_dataloader_passes_source_context(tmp_path,monkeypatch):
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
    from nnunetv2.utilities.label_handling.label_handling import LabelManager
    data=np.random.default_rng(7).normal(size=(1,20,20,20)).astype(np.float32)
    segmentation=np.zeros(data.shape,dtype=np.int16);segmentation[:,4:16,4:16,4:16]=1
    properties={"spacing":[1,.8,.8],"class_locations":{1:np.argwhere(segmentation==1)}}
    nnUNetDatasetBlosc2.save_case(data,segmentation,properties,str(tmp_path/"a"))
    p=policy();p["probability"]=1
    dataset=runtime.SpacingAwareDataset(nnUNetDatasetBlosc2(str(tmp_path),["a"]),[0,1,2])
    monkeypatch.setenv("PANSEGAI_CT_AUGMENT_AUDIT",str(tmp_path/"audit"))
    runtime.CASE_CONTEXT.logged=0
    loader=nnUNetDataLoader(dataset,1,[16,16,16],[16,16,16],LabelManager({"background":0,"foreground":1},None),
                          transforms=runtime.SourceAwareResolutionTransform(p))
    batch=next(loader)
    assert batch["data"].shape==(1,1,16,16,16) and set(torch.unique(batch["target"]).tolist()).issubset({0,1})
    assert batch["keys"]==["a"] and list((tmp_path/"audit").glob("*.jsonl"))


def test_trainer_inserts_only_one_transform_after_3d_restore(monkeypatch):
    # No network construction or training: exercise the real v2.8.1 transform hook.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/"policy.json";path.write_text(json.dumps(policy()))
        monkeypatch.setenv("PANSEGAI_CT_ARM","RESOLUTION");monkeypatch.setenv("PANSEGAI_CT_POLICY",str(path))
        trainer=object.__new__(runtime.PanSegAICTResolution100)
        arguments=dict(patch_size=np.array([40,224,224]),rotation_for_DA=(-np.pi,np.pi),
                       deep_supervision_scales=None,mirror_axes=(0,1,2),do_dummy_2d_data_aug=True,
                       use_mask_for_norm=[False],is_cascaded=False,foreground_labels=(1,),regions=None,ignore_label=None)
        pipeline=trainer.get_training_transforms(**arguments)
        names=[type(t).__name__ for t in pipeline.transforms]
        assert names.count("SourceAwareResolutionTransform")==1
        assert names.index("SourceAwareResolutionTransform")==names.index("Convert2DTo3DTransform")+1
        monkeypatch.setenv("PANSEGAI_CT_ARM","CONTROL")
        original=trainer.get_training_transforms(**arguments)
        assert len(pipeline.transforms)==len(original.transforms)+1
        assert "SourceAwareResolutionTransform" not in [type(t).__name__ for t in original.transforms]
    assert list(inspect.signature(runtime.PanSegAICTResolution100.__init__).parameters)==["self","plans","configuration","fold","dataset_json","device"]


def test_reference_container_conversion_preserves_bytes(tmp_path):
    source=tmp_path/"source";source.mkdir()
    source.joinpath("a.nii").write_bytes(b"a-test-nifti-container")
    runtime.write_reference_shell(source,tmp_path/"shell",["a"],".nii.gz")
    with gzip.open(tmp_path/"shell/a.nii.gz","rb") as handle:
        assert handle.read()==source.joinpath("a.nii").read_bytes()


def make_prediction_bundle(tmp_path):
    folder=tmp_path/"preprocessed";refs=folder/"gt_segmentations";refs.mkdir(parents=True)
    validation=tmp_path/"results/validation";validation.mkdir(parents=True)
    truth=np.zeros((4,4,4),dtype=np.uint8);truth[:2]=1
    prediction=truth.copy();prediction[0,0,0]=0;prediction[3,3,3]=1
    affine=np.diag([.8,.8,2.5,1])
    nib.save(nib.Nifti1Image(truth,affine),refs/"a.nii")
    nib.save(nib.Nifti1Image(prediction,affine),validation/"a.nii.gz")
    summary={"metric_per_case":[{"prediction_file":"a.nii.gz","metrics":{"1":{"TP":31,"FP":1,"FN":1,"Dice":62/64}}}]}
    (validation/"summary.json").write_text(json.dumps(summary))
    return folder,validation


def test_independent_metrics_match_reference_and_saved_counts(tmp_path):
    folder,validation=make_prediction_bundle(tmp_path)
    result=runtime.validate_predictions(validation,folder,["a"])
    assert result[0]["dice"]==62/64 and result[0]["recall"]==31/32
    assert result[0]["fp_ml"]==pytest.approx(.0016)


def test_geometry_and_count_mismatch_rejected(tmp_path):
    folder,validation=make_prediction_bundle(tmp_path)
    summary=json.loads((validation/"summary.json").read_text())
    summary["metric_per_case"][0]["metrics"]["1"]["FN"]=2
    (validation/"summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError): runtime.validate_predictions(validation,folder,["a"])
    with pytest.raises(ValueError): runtime.validate_predictions(validation,folder,["other"])


def test_paired_report_and_registered_grid_overlays_execute(tmp_path, notebook_project):
    """Exercise the analysis stage before committing hours to a FULL run."""
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    folder,validation=make_prediction_bundle(tmp_path)
    candidate=runtime.validate_predictions(validation,folder,["a"])
    config={"data_identifier":"nnUNetPlans_3d_fullres","spacing":[2.5,.8,.8],
            "resampling_fn_seg":"resample_data_or_seg_to_shape",
            "resampling_fn_seg_kwargs":{"is_seg":True,"order":1,"order_z":0,"force_separate_z":None},
            "architecture":{}}
    plans={"image_reader_writer":"SimpleITKIO","transpose_forward":[0,1,2],
           "configurations":{"3d_fullres":config}}
    arrays=folder/config["data_identifier"];arrays.mkdir()
    truth=np.asanyarray(nib.load(folder/"gt_segmentations/a.nii").dataobj).transpose(2,1,0)[None].astype(np.int16)
    image=np.random.default_rng(1).normal(size=truth.shape).astype(np.float32)
    props={"spacing":[2.5,.8,.8],"bbox_used_for_cropping":[[0,4],[0,4],[0,4]],
           "class_locations":{1:np.argwhere(truth==1)}}
    nnUNetDatasetBlosc2.save_case(image,truth,props,str(arrays/"a"))
    root=tmp_path/"input/baseline";root.mkdir(parents=True)
    original=root/"validation";original.mkdir()
    for source in validation.iterdir():
        if source.is_file(): (original/source.name).write_bytes(source.read_bytes())
    contract={"trainer":"nnUNetTrainer_100epochs","frozen_manifest_sha256":runtime.MANIFEST_HASH,
              "preprocessing_contract_sha256":runtime.PREPROCESS_HASH,"validation_relative_path":"validation",
              "validation_summary_sha256":runtime.file_hash(original/"summary.json")}
    (root/"fold_2_run_contract.json").write_text(json.dumps(contract))
    output=tmp_path/"analysis";output.mkdir()
    summary=runtime.paired_analysis(tmp_path/"input",folder,plans,config,{"train":["b"],"val":["a"]},2,
                                    validation,candidate,output)
    assert summary["mean_paired_dice_change"]==0 and summary["improvement_accepted"] is False
    assert (output/"paired_performance_and_tradeoffs.png").stat().st_size>1000
    assert (output/"error_overlays/a.png").stat().st_size>1000
    assert (output/"Result_Interpretation.md").exists()
    # Execute the notebook's final reporting cell as well as the worker stage.
    notebook_folder=build()
    metadata=json.loads((notebook_folder/"kernel-metadata.json").read_text())
    notebook=json.loads((notebook_folder/metadata["code_file"]).read_text())
    reporting=next("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"
                   and "PAIRED DEVELOPMENT COMPARISON" in "".join(c["source"]))
    namespace={"RUN_MODE":"FULL","OUTPUT_ROOT":output,"json":json,
               "Image":lambda **kwargs:None,"Markdown":lambda value:value,"display":lambda value:None}
    exec(reporting,namespace)
    assert (output/"lower_tail_comparison.png").exists()
    assert "## 8. Direct evidence" in (output/"Candidate_Result_Analysis.md").read_text()


def test_full_requires_exact_smoke_code_policy_split_and_budget():
    split={"train":["a"],"val":["b"]}
    approval={"status":"SMOKE_TRAIN_AND_ONE_CASE_VALIDATION_PASS","fold":2,"arm":"RESOLUTION",
              "version":runtime.VERSION,"epochs":2,"runtime_sha256":"code","policy_sha256":"policy",
              "manifest_sha256":runtime.MANIFEST_HASH,"preprocessing_sha256":runtime.PREPROCESS_HASH,
              "plans_sha256":runtime.PLAN_HASH,"split":split,"locked_cases_used":0,
              "validated_cases":["b"],"prediction_geometry_and_metrics_verified":True,
              "epoch_seconds":[250,200],
              "validation_timing":{"seconds":120,"warm_seconds":5,
                  "warm_same_patient_metrics_unchanged":True,"unique_held_out_cases":1},
              "projected_full_seconds_conservative":30400}
    runtime.validate_smoke(approval,2,"RESOLUTION","policy","code",split)
    # The measured first smoke's conservative 10.5 h projection fits the
    # reviewed 11 h worker cap; this is not permission to accept unlimited runs.
    runtime.validate_smoke({**approval,"projected_full_seconds_conservative":37826.12,
                           "epoch_seconds":[300,(37826.12-5400)/125]},
                           2,"RESOLUTION","policy","code",split)
    excessive={**approval,"epoch_seconds":[300,280],"projected_full_seconds_conservative":40400}
    with pytest.raises(ValueError,match="11-hour"):
        runtime.validate_smoke(excessive,2,"RESOLUTION","policy","code",split)
    for field,value in [("runtime_sha256","other"),("validated_cases",["a"]),
                        ("projected_full_seconds_conservative",40000),
                        ("projected_full_seconds_conservative",float("nan"))]:
        altered={**approval,field:value}
        with pytest.raises(ValueError): runtime.validate_smoke(altered,2,"RESOLUTION","policy","code",split)


def test_capacity_projection_does_not_repeat_compilation_for_each_patient():
    timing={"seconds":130,"warm_seconds":10}
    assert runtime.project_full_runtime(220,timing,74)==32900
    # More expensive/longer warm inference is still scaled and can exceed budget.
    assert runtime.project_full_runtime(220,{"seconds":140,"warm_seconds":100},74)==40440
    with pytest.raises(ValueError): runtime.project_full_runtime(220,{"seconds":130,"warm_seconds":float("nan")},74)


@pytest.mark.parametrize("changed",[False,True])
def test_warm_benchmark_reuses_one_case_and_rejects_changed_metrics(tmp_path,monkeypatch,changed):
    trainer=object.__new__(runtime.PanSegAICTResolution100)
    trainer.output_folder=str(tmp_path)
    trainer.print_to_log_file=lambda *args:None
    (tmp_path/"validation").mkdir()
    path=tmp_path/"validation/summary.json"
    calls=[]
    def validation(self,save_probabilities=False):
        calls.append(1)
        tp=11 if changed and len(calls)==2 else 10
        path.write_text(json.dumps({"metric_per_case":[{"prediction_file":"b.nii.gz",
            "metrics":{"1":{"TP":tp,"FP":2,"FN":3,"Dice":.8}}}]}))
    monkeypatch.setattr(runtime.nnUNetTrainer_100epochs,"perform_actual_validation",validation)
    moments=iter([0,130,130,140])
    monkeypatch.setattr(runtime.time,"monotonic",lambda:next(moments))
    monkeypatch.setenv("PANSEGAI_CT_MODE","SMOKE")
    timing_file=tmp_path/"timing.json"
    monkeypatch.setenv("PANSEGAI_CT_VALIDATION_TIMING",str(timing_file))
    if changed:
        with pytest.raises(ValueError,match="changed"): trainer.perform_actual_validation()
    else:
        trainer.perform_actual_validation()
        timing=json.loads(timing_file.read_text())
        assert timing["seconds"]==130 and timing["warm_seconds"]==10
        assert timing["warm_same_patient_metrics_unchanged"] and timing["unique_held_out_cases"]==1
    assert len(calls)==2


def test_generated_notebook_privacy_inputs_and_python_syntax(notebook_project):
    folder=build()
    metadata=json.loads((folder/"kernel-metadata.json").read_text())
    assert metadata["is_private"] is True
    assert metadata["dataset_sources"]==["haleyyt/nnu-net-msd-task07-merged-preprocessing-output","haleyyt/haleyyt"]
    assert len(metadata["kernel_sources"])==1
    notebook=json.loads((folder/metadata["code_file"]).read_text())
    assert len(notebook["cells"])>=15
    for cell in notebook["cells"]:
        if cell["cell_type"]=="code": compile("".join(cell["source"]),"test-generated","exec")
    with pytest.raises(ValueError): build(mode="FULL")
