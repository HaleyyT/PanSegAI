"""Synthetic CPU tests, never Kaggle execution/capacity evidence."""
from datetime import datetime, timezone
import copy
import json
from pathlib import Path
import sys

import pytest
import torch
from types import SimpleNamespace
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ct_appearance_staged_runtime as staged
import build_ct_appearance_staged_notebooks as builder


def test_original_failed_gate_remains_failed_when_two_sessions_fit():
    workloads = {"a": 80, "b": 80, "c": 225, **{f"c{i}": 80 for i in range(71)}}
    timing = dict(repeat_metrics_unchanged=True, cases=[dict(case_id=c, tile_count=workloads[c],
                  cold_seconds=seconds + 10, warm_seconds=seconds) for c, seconds in [("a", 105), ("b", 103), ("c", 265)]])
    result = staged.stage_capacity([291.52, 221.4, 220.15, 220.43, 219.87], timing, workloads, ["a", "b", "c"], 282.45, 300.)
    assert result["per_stage_runtime_gate_pass"]
    assert not result["original_end_to_end_gate"]["full_runtime_gate_pass"]
    assert result["combined_seconds"] > 36000
    assert result["training_stage_seconds"] < 36000 and result["evaluation_stage_seconds"] < 36000


def test_quota_does_not_double_t4s_but_includes_other_jobs_and_both_stages():
    quota = dict(source="official_kaggle_quota", account="haleyyt", checked_at_utc=datetime.now(timezone.utc).isoformat(),
                 remaining_gpu_hours=21., reserved_active_gpu_hours=3., active_allocations_verified=True,
                 quota_policy="observed_t4x2_session_hours_v1")
    staged.quota_gate(quota, 12.4 * 3600)
    with pytest.raises(ValueError):
        staged.quota_gate(dict(quota, remaining_gpu_hours=16.), 12.4 * 3600)
    with pytest.raises(ValueError):
        staged.quota_gate(dict(quota, active_allocations_verified=False), 12.4 * 3600)


def test_training_defers_only_final_inference(tmp_path, monkeypatch):
    obj = object.__new__(staged.PanSegAICTAppearanceStaged100)
    obj.output_folder = str(tmp_path)
    monkeypatch.setenv("PANSEGAI_CT_STAGE", "TRAIN")
    obj.perform_actual_validation()
    assert json.loads((tmp_path / "final_inference_deferred.json").read_text())["online_validation_unchanged"]
    assert not (tmp_path / "validation").exists()
    assert staged.PanSegAICTAppearanceStaged100.get_dataloaders is staged.base.PanSegAIBoundedAppearance100.get_dataloaders
    assert staged.PanSegAICTAppearanceStaged100.do_split is staged.base.PanSegAIBoundedAppearance100.do_split


def test_evaluation_uses_unchanged_base_inference(tmp_path, monkeypatch):
    obj = object.__new__(staged.PanSegAICTAppearanceStaged100)
    calls = []
    monkeypatch.setattr(staged.base.PanSegAIBoundedAppearance100, "perform_actual_validation", lambda self, save: calls.append(save))
    monkeypatch.setenv("PANSEGAI_CT_STAGE", "EVALUATE")
    obj.perform_actual_validation()
    assert calls == [True]


@pytest.fixture
def transfer(tmp_path):
    output = tmp_path / "training"
    results = output / "nnUNet_results"
    model = results / "Dataset901_MSDTask07CT" / f"{staged.TRAINER}__nnUNetPlans__3d_fullres"
    fold = model / "fold_2"
    fold.mkdir(parents=True)
    checkpoint = fold / "checkpoint_final.pth"
    torch.save(dict(current_epoch=5, trainer_name=staged.TRAINER, network_weights={"weight": torch.ones(1)}), checkpoint)
    for path in [fold / "initialisation.json", fold / "dataloader_scope.json", fold / "final_inference_deferred.json", model / "plans.json", model / "dataset.json"]:
        path.write_text("{}")
    handover = staged.export_transfer(results, checkpoint, output)
    record = dict(status="CT_APPEARANCE_TRAIN_STAGE_PASS", version=staged.VERSION, mode="PILOT", epochs=5,
                  stage="TRAIN", final_inference_executed=False, binding={"fixture": True}, split={"train": ["train"], "val": ["val"]}, transfer=handover)
    contract = output / "experiment_contract.json"
    contract.write_text(json.dumps(record))
    return contract, record


def test_checkpoint_transfer_rejects_wrong_hash_mutation_and_wrong_epoch(transfer):
    contract, record = transfer
    staged.verify_transfer(contract, staged.sha(contract), record["binding"], record["split"], "PILOT")
    for bad_hash, mode, binding in [("0" * 64, "PILOT", record["binding"]), (staged.sha(contract), "FULL", record["binding"]), (staged.sha(contract), "PILOT", {})]:
        with pytest.raises(ValueError):
            staged.verify_transfer(contract, bad_hash, binding, record["split"], mode)
    checkpoint = contract.parent / "transfer_model" / record["transfer"]["checkpoint"]
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        staged.verify_transfer(contract, staged.sha(contract), record["binding"], record["split"], "PILOT")


def test_transfer_rejects_extra_file_and_path_escape(transfer):
    contract, record = transfer
    package = contract.parent / "transfer_model"
    (package / "unreviewed.txt").write_text("unexpected")
    with pytest.raises(ValueError, match="inventory"):
        staged.verify_transfer(contract, staged.sha(contract), record["binding"], record["split"], "PILOT")


def test_old_smoke_can_never_approve_sequential_full():
    with pytest.raises(ValueError, match="new staged five-epoch"):
        staged.approve_full(dict(status="APPEARANCE_SMOKE_EXECUTION_PASS"), {}, {}, {}, [], {})


@pytest.mark.parametrize("stage", builder.NAMES)
def test_notebooks_compile_and_disabled_execution_is_noop(stage):
    notebook = builder.build(stage)
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "notebook", "exec"), namespace)
    assert namespace["EXECUTE"] is False
    assert "WORK" not in namespace and "subprocess" not in namespace
    assert namespace["STAGE"] == stage
    assert namespace["RUN_MODE"] == ("PILOT" if stage == "PILOT_CHAIN" else "FULL")


def test_builder_rejects_mismatched_embedded_source():
    with pytest.raises(ValueError, match="exact staged implementation"):
        builder.build("TRAIN", approval={"binding": {"source_sha256": {}}})


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """Execute real staged reporting/transfer/export checks; fake GPU boundary."""
    import nnunetv2
    folder = tmp_path / "inputs/Dataset901_MSDTask07CT"
    refs = folder / "gt_segmentations"
    refs.mkdir(parents=True)
    (folder / "arrays").mkdir()
    split = dict(train=[f"TRAIN_{i:03d}" for i in range(149)], val=[f"CASE_{i:03d}" for i in range(74)])
    mask = np.zeros((8, 9, 10), dtype=np.uint8)
    mask[2:6, 2:7, 2:8] = 1
    for case in split["val"]:
        nib.save(nib.Nifti1Image(mask, np.diag([1., 2., 3., 1.])), refs / f"{case}.nii.gz")
    for name in ("nnUNetPlans.json", "dataset.json"):
        (folder / name).write_text("{}")
    config = dict(data_identifier="arrays", patch_size=[4, 8, 8])
    monkeypatch.setattr(staged.base, "inspect_data", lambda *a: (folder, {}, config, {}, split, {"synthetic_only": True}, {}))
    monkeypatch.setattr(staged.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(staged.torch.cuda, "get_device_name", lambda _: "SYNTHETIC_NO_REAL_GPU")
    monkeypatch.setattr(staged.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(staged.blosc2, "open", lambda *a, **kw: SimpleNamespace(shape=(1, 4, 8, 8)))
    worker = tmp_path / "worker"
    worker.mkdir()
    source = worker / "ct_appearance_staged_runtime.py"
    source.write_bytes(Path(staged.__file__).read_bytes())
    (worker / "embedded_source_hashes.json").write_text(json.dumps({source.name: staged.sha(source)}))
    monkeypatch.setattr(staged, "__file__", str(source))
    package = tmp_path / "installed_nnunet"
    (package / "training/nnUNetTrainer").mkdir(parents=True)
    monkeypatch.setattr(nnunetv2, "__file__", str(package / "__init__.py"))
    def qc(folder, config, split, settings, output):
        directory = output / "training_qc"
        directory.mkdir()
        path = directory / "index.json"
        path.write_text('{"synthetic_fixture_not_visual_qc":true}')
        return staged.sha(path)
    monkeypatch.setattr(staged.base, "training_qc", qc)
    calls = []
    def fake_worker(command, log, env, timeout):
        stage, mode = env["PANSEGAI_CT_STAGE"], env["PANSEGAI_AP_MODE"]
        calls.append((stage, mode, list(command)))
        epochs = 5 if mode == "SMOKE" else 100
        output = log.parent
        model = Path(env["nnUNet_results"]) / "Dataset901_MSDTask07CT" / f"{staged.TRAINER}__nnUNetPlans__3d_fullres"
        fold = model / "fold_2"
        fold.mkdir(parents=True, exist_ok=True)
        if stage == "TRAIN":
            assert "--val" not in command and "--c" not in command
            for name in ("plans.json", "dataset.json"):
                (model / name).write_text("{}")
            torch.save(dict(current_epoch=epochs, trainer_name=staged.TRAINER,
                            network_weights={"weight": torch.ones(1)}), fold / "checkpoint_final.pth")
            (fold / "initialisation.json").write_text('{"initial_state_sha256":"synthetic_initial"}')
            (fold / "dataloader_scope.json").write_text(json.dumps(dict(training_cases=sorted(split["train"]),
                        validation_cases=sorted(split["val"]), validation_transform=["RemoveLabelTransform"])))
            (fold / "final_inference_deferred.json").write_text('{"final_inference_executed":false}')
            audit = output / "augmentation_audit"
            audit.mkdir()
            row = dict(labels_sha256_before="same", labels_sha256_after="same", maximum_absolute_delta=.01,
                       bound=.1, robust_span=1., actually_applied=True)
            (audit / "synthetic.jsonl").write_text((json.dumps(row) + "\n") * 256)
            log.write_text("train_loss 0.1\nval_loss 0.2\nEpoch time: 1.0 s\n" * epochs)
            return
        assert "--val" in command and "--c" not in command
        log.write_text("Synthetic evaluation only; NO training.\n")
        selected = json.loads(Path(env["PANSEGAI_AP_SELECTION"]).read_text())["selected_cases"]
        cases = selected if mode == "SMOKE" else split["val"]
        validation = fold / "validation"
        validation.mkdir()
        rows = []
        for case in cases:
            nib.save(nib.load(refs / f"{case}.nii.gz"), validation / f"{case}.nii.gz")
            native = mask.transpose(2, 1, 0)
            np.savez_compressed(validation / f"{case}.npz", probabilities=np.stack([1-native, native]).astype(np.float32))
            rows.append(dict(prediction_file=case + ".nii.gz", metrics={"1": dict(TP=int(mask.sum()), FP=0, FN=0, Dice=1.)}))
        (validation / "summary.json").write_text(json.dumps(dict(metric_per_case=rows)))
        timing = dict(repeat_metrics_unchanged=True, cases=[dict(case_id=c, tile_count=1, cold_seconds=2., warm_seconds=1.) for c in selected])
        Path(env["PANSEGAI_AP_TIMING"]).write_text(json.dumps(timing))
    monkeypatch.setattr(staged.base.mri_inputs, "run_training", fake_worker)
    def run(stage, mode, training_contract=None, approval=None, review=None, quota=None):
        output = tmp_path / f"{stage}_{mode}"
        args = SimpleNamespace(input_root=folder.parent, output_root=output, stage=stage, mode=mode,
                               notebook_setup_seconds=0., training_contract=training_contract,
                               training_contract_sha256=staged.sha(training_contract) if training_contract else None,
                               approval=approval, review=review, quota=quota)
        return output, staged.run_stage(args)
    return SimpleNamespace(run=run, tmp=tmp_path, calls=calls)


def test_real_reporting_pipeline_pilot_then_full_149_train_74_evaluation(pipeline):
    a_root, a = pipeline.run("TRAIN", "PILOT")
    assert a["epochs"] == 5 and a["final_inference_executed"] is False
    assert len(a["split"]["train"]) == 149 and len(a["split"]["val"]) == 74
    b_root, pilot = pipeline.run("EVALUATE", "PILOT", a_root / "experiment_contract.json")
    assert len(pilot["validated_cases"]) == 3 and pilot["checkpoint_transfer_verified"]
    pilot.update(status="CT_APPEARANCE_STAGED_PILOT_PASS", stage="PILOT_CHAIN")
    review = dict(status="CT_APPEARANCE_STAGED_PILOT_REVIEW_PASS", reviewer="SYNTHETIC_TEST_ONLY",
                  reviewed_at_utc=datetime.now(timezone.utc).isoformat(), visual_qc_accepted=True,
                  exports_independently_verified=True, checkpoint_transfer_verified=True, duplicate_check_completed=True,
                  canonical_contract_sha256=staged.canonical_sha(pilot), qc_index_sha256=pilot["qc_index_sha256"])
    quota = dict(source="official_kaggle_quota", account="haleyyt", checked_at_utc=datetime.now(timezone.utc).isoformat(),
                 remaining_gpu_hours=30., reserved_active_gpu_hours=0., active_allocations_verified=True,
                 quota_policy="observed_t4x2_session_hours_v1", synthetic_fixture_never_actual_quota=True)
    paths = []
    for name, obj in [("pilot", pilot), ("review", review), ("quota", quota)]:
        path = pipeline.tmp / f"{name}.json"
        path.write_text(json.dumps(obj))
        paths.append(path)
    a_root, full_a = pipeline.run("TRAIN", "FULL", approval=paths[0], review=paths[1], quota=paths[2])
    assert full_a["epochs"] == 100
    b_root, full_b = pipeline.run("EVALUATE", "FULL", a_root / "experiment_contract.json", *paths)
    assert full_b["epochs"] == 100 and len(full_b["validated_cases"]) == 74
    assert len((b_root / "case_metrics.csv").read_text().splitlines()) == 75
    assert full_a["checkpoint_sha256"] == full_b["checkpoint_sha256"]
    assert [(a, b) for a, b, _ in pipeline.calls] == [("TRAIN", "SMOKE"), ("EVALUATE", "SMOKE"), ("TRAIN", "FULL"), ("EVALUATE", "FULL")]


def test_full_without_new_review_never_reaches_gpu_boundary(pipeline):
    with pytest.raises(ValueError, match="new staged pilot"):
        pipeline.run("TRAIN", "FULL")
    assert pipeline.calls == []
