"""Exercise the real run/report path with synthetic exports and NO GPU job.

Only input discovery, GPU availability, QC preview and training-launch boundaries
are replaced. Checkpoint/log/audit/export verification and final JSON reporting
execute normally. These fixtures must NEVER be accepted as real smoke evidence.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import nibabel as nib
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import appearance_augmentation_runtime as runtime


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    import nnunetv2
    input_root = tmp_path / "immutable_input"
    folder = input_root / "Dataset902_PanSegAIMRIT2"
    (folder / "arrays").mkdir(parents=True)
    refs = folder / "gt_segmentations"
    refs.mkdir()
    cases = [f"SYNTHETIC_{i:04d}" for i in range(100)]
    split = dict(train=[f"TRAIN_{i:04d}" for i in range(200)], val=cases)
    mask = np.zeros((8, 9, 10), dtype=np.uint8)
    mask[2:6, 2:7, 2:8] = 1
    for case in cases:
        nib.save(nib.Nifti1Image(mask, np.diag([1., 2., 3., 1.])), refs / f"{case}.nii.gz")
    (folder / "dataset.json").write_text("{}")
    (folder / "splits_final.json").write_text(json.dumps([split] * 3))
    config = dict(data_identifier="arrays", patch_size=[4, 8, 8])
    metadata = {c: dict(source="SYNTHETIC", native_coarse_spacing_mm=3., native_anisotropy=3.) for c in cases}
    monkeypatch.setattr(runtime, "inspect_data", lambda root, modality: (folder, {}, config, {}, split, {"synthetic_only": True}, metadata))
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "get_device_name", lambda _: "SYNTHETIC_NO_GPU_USED")
    monkeypatch.setattr(runtime.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runtime.blosc2, "open", lambda *a, **kw: SimpleNamespace(shape=(1, 4, 8, 8)))
    worker = tmp_path / "embedded_worker"
    worker.mkdir()
    worker_file = worker / "appearance_augmentation_runtime.py"
    worker_file.write_bytes(Path(runtime.__file__).read_bytes())
    (worker / "embedded_source_hashes.json").write_text(json.dumps({worker_file.name: runtime.sha(worker_file)}))
    monkeypatch.setattr(runtime, "__file__", str(worker_file))
    package = tmp_path / "fake_installed_nnunet" / "__init__.py"
    package.parent.mkdir()
    (package.parent / "training/nnUNetTrainer").mkdir(parents=True)
    monkeypatch.setattr(nnunetv2, "__file__", str(package))
    def qc(folder, config, split, settings, output):
        directory = output / "training_qc"
        directory.mkdir()
        index = directory / "index.json"
        index.write_text(json.dumps(dict(synthetic_fixture_not_real_qc=True)))
        return runtime.sha(index)
    monkeypatch.setattr(runtime, "training_qc", qc)
    calls = []
    def fake_training(command, log_path, env, timeout):
        # This is the boundary that would launch nnUNetv2_train on Kaggle.
        calls.append(dict(mode=env["PANSEGAI_AP_MODE"], arm=env["PANSEGAI_AP_ARM"]))
        output = Path(log_path).parent
        selected = json.loads(Path(env["PANSEGAI_AP_SELECTION"]).read_text())["selected_cases"]
        mode = env["PANSEGAI_AP_MODE"]
        scope = runtime.execution_scope(mode, selected, split)
        result = output / "nnUNet_results/fold_2"
        validation = result / "validation"
        validation.mkdir(parents=True)
        torch.save(dict(current_epoch=scope["epochs"], trainer_name=runtime.TRAINER,
                        network_weights={"synthetic_weight": torch.ones(1)}), result / "checkpoint_final.pth")
        (result / "initialisation.json").write_text(json.dumps(dict(initial_state_sha256="synthetic_initial_weight")))
        # Deliberately NO status/epochs/cases keys: this caught Version1's
        # execution-scope variable being overwritten by this unrelated audit.
        (result / "dataloader_scope.json").write_text(json.dumps(dict(training_cases=sorted(split["train"]),
                         validation_cases=sorted(split["val"]), validation_transform=["RemoveLabelTransform"])))
        audit = Path(env["PANSEGAI_AP_AUDIT"])
        audit.mkdir()
        row = dict(labels_sha256_before="same", labels_sha256_after="same", maximum_absolute_delta=.01,
                   bound=.1, robust_span=1., actually_applied=env["PANSEGAI_AP_ARM"] == "APPEARANCE")
        (audit / "synthetic_worker.jsonl").write_text((json.dumps(row) + "\n") * 256)
        Path(log_path).write_text("train_loss 0.1\nval_loss 0.2\nEpoch time: 1.0 s\n" * scope["epochs"])
        summaries = []
        for case in scope["cases"]:
            source = nib.load(refs / f"{case}.nii.gz")
            nib.save(source, validation / f"{case}.nii.gz")
            native = mask.transpose(2, 1, 0)
            np.savez_compressed(validation / f"{case}.npz", probabilities=np.stack([1 - native, native]).astype(np.float32))
            summaries.append(dict(prediction_file=case + ".nii.gz", metrics={"1": dict(TP=int(mask.sum()), FP=0, FN=0, Dice=1.)}))
        (validation / "summary.json").write_text(json.dumps(dict(metric_per_case=summaries)))
        timing = dict(repeat_metrics_unchanged=True, cases=[dict(case_id=c, tile_count=1, cold_seconds=2., warm_seconds=1.) for c in selected])
        Path(env["PANSEGAI_AP_TIMING"]).write_text(json.dumps(timing))
    monkeypatch.setattr(runtime.mri_inputs, "run_training", fake_training)
    def execute(mode, arm="APPEARANCE", approval=None, review=None, quota=None):
        output = tmp_path / f"result_{arm}_{mode}"
        args = SimpleNamespace(input_root=input_root, output_root=output, modality="MRI", mode=mode, arm=arm,
                               notebook_setup_seconds=0., approval=approval, review=review, quota=quota)
        runtime.run(args)
        return output, json.loads((output / "experiment_contract.json").read_text())
    return SimpleNamespace(execute=execute, calls=calls, tmp=tmp_path, input_root=input_root)


@pytest.mark.parametrize("arm", ["CONTROL", "APPEARANCE"])
def test_one_case_reports_after_audit_without_shadowing_execution(pipeline, arm):
    output, contract = pipeline.execute("ONE_CASE", arm)
    assert contract["status"] == "APPEARANCE_ONE_CASE_EXECUTION_PASS"
    assert contract["epochs"] == 1 and len(contract["validated_cases"]) == 1
    assert contract["full_admission_eligible"] is False and "capacity" not in contract
    assert json.loads((output / "augmentation_audit_summary.json").read_text())["labels_unchanged"]
    assert len(pipeline.calls) == 1


def reviewed_capacity(pipeline):
    output, contract = pipeline.execute("SMOKE")
    assert contract["status"] == "APPEARANCE_SMOKE_EXECUTION_PASS"
    assert contract["epochs"] == 5 and len(contract["validated_cases"]) == 3
    assert contract["capacity"]["full_runtime_gate_pass"]
    review = dict(status="BOUNDED_APPEARANCE_SMOKE_REVIEW_PASS", reviewer="SYNTHETIC_TEST_ONLY",
                  reviewed_at_utc=datetime.now(timezone.utc).isoformat(), visual_qc_accepted=True,
                  exports_independently_verified=True, duplicate_check_completed=True,
                  qc_index_sha256=contract["qc_index_sha256"],
                  canonical_contract_sha256=hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest())
    quota = dict(source="official_kaggle_quota", account="SYNTHETIC_TEST_ONLY", checked_at_utc=datetime.now(timezone.utc).isoformat(),
                 remaining_gpu_hours=30., reserved_active_gpu_hours=0.)
    paths = []
    for name, obj in (("approval", contract), ("review", review), ("quota", quota)):
        path = pipeline.tmp / (name + ".json")
        path.write_text(json.dumps(obj))
        paths.append(path)
    return paths


def test_full_reporting_traverses_real_approval_and_all_100_exports(pipeline):
    approval, review, quota = reviewed_capacity(pipeline)
    output, contract = pipeline.execute("FULL", approval=approval, review=review, quota=quota)
    assert contract["status"] == "APPEARANCE_FULL_EXECUTION_PASS"
    assert contract["epochs"] == 100 and len(contract["validated_cases"]) == 100
    assert len(contract["epoch_seconds"]) == 100
    assert len((output / "case_metrics.csv").read_text().splitlines()) == 101
    assert contract["improvement_proven"] is False
    assert [c["mode"] for c in pipeline.calls] == ["SMOKE", "FULL"]


def test_full_without_approval_never_reaches_training_boundary(pipeline):
    with pytest.raises(ValueError, match="reviewed smoke"):
        pipeline.execute("FULL")
    assert pipeline.calls == []


def test_repair_is_nonexecuting_and_has_only_quick_save_authority():
    import ast
    import quicksave_mri_appearance_repair as repair
    from prepare_appearance_kaggle import configuration
    notebook = repair.repair_notebook()
    assert configuration(notebook) == dict(EXECUTE=False, MODALITY="MRI", EXPERIMENT_ARM="APPEARANCE", RUN_MODE="ONE_CASE", FOLD=2, SEED=20261008)
    tree = ast.parse(Path(repair.__file__).read_text())
    execution_attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "QUICK_SAVE" in execution_attributes and "SAVE_AND_RUN_ALL" not in execution_attributes


def test_authorised_rerun_enables_only_the_reviewed_mri_one_case_repair():
    if not (Path(__file__).resolve().parents[1] / 'scripts/submit_appearance_smoke.py').exists():
        pytest.skip("Requires a private capstone fixture or operational script")
    import quicksave_mri_appearance_repair as repair
    import rerun_mri_appearance_smoke as rerun
    from prepare_appearance_kaggle import configuration
    notebook = repair.repair_notebook()
    activated = rerun.activate_reviewed_repair(notebook)
    assert configuration(notebook)["EXECUTE"] is False
    assert configuration(activated) == dict(EXECUTE=True, MODALITY="MRI", EXPERIMENT_ARM="APPEARANCE", RUN_MODE="ONE_CASE", FOLD=2, SEED=20261008)
    assert repair.embedded_sources(activated) == repair.embedded_sources(notebook)
    with pytest.raises(ValueError, match="disabled MRI ONE_CASE"):
        rerun.activate_reviewed_repair(activated)
