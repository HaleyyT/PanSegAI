"""E2 safeguards: real sampling change, stock validation and bound smoke evidence."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("torch", reason="Install the nnunet extra for CPU experiment-runtime tests")
pytest.importorskip("nnunetv2", reason="Install the nnunet extra for pinned loader tests")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ct_sampling_runtime as runtime
import build_ct_sampling_notebook as builder


def test_batch_two_nominal_change_is_noop_but_candidate_is_not():
    assert runtime.sampling_policy(2, "CONTROL")["expected_forced_foreground_fraction"] == .5
    assert runtime.sampling_policy(2, "SAMPLING")["expected_forced_foreground_fraction"] == .67
    assert 2 - round(2 * (1 - .50)) == 2 - round(2 * (1 - .33))


def test_actual_probabilistic_decisions_and_audit(tmp_path, monkeypatch):
    # Exercise the actual pinned nnU-Net decision function without loading CT.
    loader = object.__new__(runtime.AuditedSamplingLoader)
    loader.oversample_foreground_percent = .67
    loader._original_decision = loader._probabilistic_oversampling
    loader._audit_count = 0
    monkeypatch.setenv("PANSEGAI_CT_SAMPLING_AUDIT", str(tmp_path))
    np.random.seed(8)
    values = [loader.audited_decision(i % 2) for i in range(10000)]
    assert .65 < np.mean(values) < .69
    lines = [json.loads(line) for p in tmp_path.glob("*.jsonl") for line in p.read_text().splitlines()]
    assert len(lines) == 256
    assert {r["force_foreground"] for r in lines} == {True, False}


def test_real_loader_produces_valid_unchanged_patch_shape(tmp_path, monkeypatch):
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    from nnunetv2.utilities.label_handling.label_handling import LabelManager
    data = np.random.default_rng(8).normal(size=(1, 20, 20, 20)).astype(np.float32)
    label = np.zeros(data.shape, dtype=np.int16); label[:, 5:15, 5:15, 5:15] = 1
    properties = {"spacing": [1, 1, 1], "class_locations": {1: np.argwhere(label == 1)}}
    nnUNetDatasetBlosc2.save_case(data, label, properties, str(tmp_path / "a"))
    monkeypatch.setenv("PANSEGAI_CT_SAMPLING_AUDIT", str(tmp_path / "audit"))
    loader = runtime.AuditedSamplingLoader(nnUNetDatasetBlosc2(str(tmp_path), ["a"]), 2,
                    [16, 16, 16], [16, 16, 16], LabelManager({"background": 0, "foreground": 1}, None),
                    oversample_foreground_percent=.67, probabilistic_oversampling=True)
    batch = next(loader)
    assert batch["data"].shape == (2, 1, 16, 16, 16)
    assert batch["target"].shape == (2, 1, 16, 16, 16)
    assert set(np.unique(batch["target"])) <= {-1, 0, 1}
    assert np.isfinite(batch["data"]).all()
    assert list((tmp_path / "audit").glob("*.jsonl"))


def test_validation_policy_unchanged_and_no_resolution_transform():
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    assert runtime.PanSegAICTSampling100.get_training_transforms is nnUNetTrainer.get_training_transforms
    assert runtime.PanSegAICTSampling100.get_tr_and_val_datasets is nnUNetTrainer.get_tr_and_val_datasets
    for arm in ("SAMPLING", "CONTROL"):
        p = runtime.sampling_policy(2, arm)
        assert p["validation_probability"] == .33
        assert p["validation_probabilistic"] is False
        assert p["new_resolution_augmentation"] is False


@pytest.mark.parametrize("arm,probability,probabilistic", [("SAMPLING", .67, True), ("CONTROL", .33, False)])
def test_loader_wiring_keeps_validation_stock(monkeypatch, arm, probability, probabilistic):
    from types import SimpleNamespace
    monkeypatch.setenv("PANSEGAI_CT_ARM", arm)
    captured = []
    def fake_loader(*args, **kwargs):
        captured.append((args, kwargs))
        return iter(["warmup"])
    monkeypatch.setattr(runtime, "AuditedSamplingLoader", fake_loader)
    monkeypatch.setattr(runtime, "nnUNetDataLoader", fake_loader)
    monkeypatch.setattr(runtime, "get_allowed_n_proc_DA", lambda: 0)
    monkeypatch.setattr(runtime, "SingleThreadedAugmenter", lambda loader, transform: loader)
    trainer = object.__new__(runtime.PanSegAICTSampling100)
    trainer.dataset_class = object
    trainer.configuration_manager = SimpleNamespace(patch_size=[8, 8, 8], use_mask_for_norm=[False])
    trainer.label_manager = SimpleNamespace(foreground_labels=[1], has_regions=False, ignore_label=None)
    trainer.is_cascaded = False; trainer.batch_size = 2
    trainer._get_deep_supervision_scales = lambda: None
    trainer.configure_rotation_dummyDA_mirroring_and_inital_patch_size = lambda: (None, False, [10, 10, 10], (0, 1, 2))
    trainer.get_training_transforms = lambda *a, **kw: "stock_train_transform"
    trainer.get_validation_transforms = lambda *a, **kw: "stock_val_transform"
    trainer.get_tr_and_val_datasets = lambda: ("train_only", "heldout_only")
    trainer.print_to_log_file = lambda *a: None
    trainer.get_dataloaders()
    assert captured[0][0][0] == "train_only"
    assert captured[0][1]["oversample_foreground_percent"] == probability
    assert captured[0][1]["probabilistic_oversampling"] is probabilistic
    assert captured[1][0][0] == "heldout_only"
    assert captured[1][1]["oversample_foreground_percent"] == .33
    assert captured[1][1]["probabilistic_oversampling"] is False
    assert captured[0][0][3] == captured[1][0][3] == [8, 8, 8]


def test_missing_foreground_is_not_silently_accepted(tmp_path):
    import pickle
    root = tmp_path / "arrays"; root.mkdir()
    (root / "a.pkl").write_bytes(pickle.dumps({"class_locations": {1: np.array([[0, 1, 1, 1]])}}))
    runtime.verify_training_foreground(tmp_path, {"data_identifier": "arrays"}, ["a"])
    (root / "a.pkl").write_bytes(pickle.dumps({"class_locations": {1: []}}))
    with pytest.raises(ValueError, match="No pancreas foreground"):
        runtime.verify_training_foreground(tmp_path, {"data_identifier": "arrays"}, ["a"])


def smoke():
    split = {"train": ["a", "b"], "val": ["c", "d"]}
    binding = {"runtime_sha256": "test", "policy": runtime.sampling_policy(2, "SAMPLING")}
    evidence = dict(status="SMOKE_TRAIN_AND_ONE_CASE_VALIDATION_PASS", version=runtime.VERSION,
                    mode="SMOKE", epochs=2, fold=2, arm="SAMPLING", seed=8,
                    binding=binding, split=split, validated_cases=["c"], locked_cases_used=0,
                    prediction_geometry_and_metrics_verified=True, epoch_seconds=[100, 90],
                    validation_timing={"seconds": 100, "warm_seconds": 10,
                                       "warm_same_patient_metrics_unchanged": True, "unique_held_out_cases": 1})
    return evidence, binding, split


def test_matching_smoke_accepted():
    evidence, binding, split = smoke()
    runtime.validate_smoke(evidence, 2, "SAMPLING", 8, binding, split)


@pytest.mark.parametrize("field,value", [("seed", 9), ("epochs", 100), ("arm", "CONTROL"),
                                         ("locked_cases_used", 1), ("validated_cases", ["a"])])
def test_mismatched_smoke_rejected(field, value):
    evidence, binding, split = smoke()
    evidence[field] = value
    with pytest.raises(ValueError):
        runtime.validate_smoke(evidence, 2, "SAMPLING", 8, binding, split)


def test_stale_code_rejected():
    evidence, binding, split = smoke()
    changed = copy.deepcopy(binding); changed["runtime_sha256"] = "changed"
    with pytest.raises(ValueError):
        runtime.validate_smoke(evidence, 2, "SAMPLING", 8, changed, split)


def test_over_budget_rejected():
    evidence, binding, split = smoke(); evidence["epoch_seconds"] = [400, 390]
    with pytest.raises(ValueError, match="10h"):
        runtime.validate_smoke(evidence, 2, "SAMPLING", 8, binding, split)


def test_generated_notebook_defaults_and_syntax():
    notebook = builder.build()
    codes = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert 'RUN_MODE = "SMOKE"' in codes[0]
    assert 'FOLD_TO_TRAIN = 2' in codes[0]
    for cell in codes:
        compile(cell, "test-notebook", "exec")
    assert "nnUNetTrainer_100epochs" in "\n".join(codes)
