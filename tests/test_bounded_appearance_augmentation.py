"""CPU invariants and guarded notebook tests; these are NOT GPU training PASS."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bounded_appearance_augmentation as aug
import appearance_augmentation_runtime as runtime
import appearance_evaluation as metrics
import build_appearance_notebooks as builder
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


@pytest.fixture
def patch():
    g = torch.Generator().manual_seed(5)
    image = torch.randn((1, 4, 20, 24), generator=g)
    seg = torch.zeros_like(image, dtype=torch.int16)
    seg[:, :, :2, :] = -1
    seg[:, :, 8:14, 8:14] = 1
    return image, seg


@pytest.mark.parametrize("modality", ["CT", "MRI"])
def test_operator_is_bounded_replayable_and_label_safe(patch, modality):
    x, seg = patch
    old_x, old_seg = x.clone(), seg.clone()
    state = torch.random.get_rng_state().clone()
    a, record = aug.augment(x, seg, aug.policy(modality), torch.Generator().manual_seed(1), force=True)
    b, second = aug.augment(x, seg, aug.policy(modality), torch.Generator().manual_seed(1), force=True)
    assert record["actually_applied"]
    assert record == second and torch.equal(a, b)
    assert torch.equal(x, old_x) and torch.equal(seg, old_seg)
    assert torch.equal(state, torch.random.get_rng_state())
    assert record["maximum_absolute_delta"] <= record["bound"] + 1e-6
    assert a.min() >= x.min() and a.max() <= x.max()
    assert torch.equal(a[:, :, :4], x[:, :, :4])  # Padding plus receptive-field exclusion.
    assert torch.equal(a[:, :, -2:], x[:, :, -2:])


def test_operator_does_not_use_foreground_class(patch):
    x, seg = patch
    no_foreground = seg.clone()
    no_foreground[no_foreground == 1] = 0
    a, _ = aug.augment(x, seg, aug.policy("CT"), torch.Generator().manual_seed(1), force=True)
    b, _ = aug.augment(x, no_foreground, aug.policy("CT"), torch.Generator().manual_seed(1), force=True)
    assert torch.equal(a, b)


def test_no_cross_slice_convolution(patch):
    x, seg = patch
    x[:, 1:] = x[:, :1]
    seg[:, 1:] = seg[:, :1]
    y, _ = aug.augment(x, seg, aug.policy("MRI"), torch.Generator().manual_seed(1), force=True)
    assert torch.equal(y[:, 0], y[:, 1]) and torch.equal(y[:, 1], y[:, 3])


def test_constant_and_padding_skip():
    x = torch.zeros((1, 2, 12, 12))
    for seg in (torch.zeros_like(x), torch.full_like(x, -1)):
        y, record = aug.augment(x, seg, aug.policy("CT"), torch.Generator().manual_seed(1), force=True)
        assert torch.equal(y, x) and not record["actually_applied"]


@pytest.mark.parametrize("bad", ["nonfinite", "label", "channels"])
def test_bad_inputs_fail_closed(patch, bad):
    x, seg = patch
    if bad == "nonfinite":
        x[0, 0, 0, 0] = float("nan")
    elif bad == "label":
        seg[0, 0, 0, 0] = 2
    else:
        x, seg = x.repeat(2, 1, 1, 1), seg.repeat(2, 1, 1, 1)
    with pytest.raises(ValueError):
        aug.augment(x, seg, aug.policy("CT"), torch.Generator().manual_seed(1), force=True)


def test_control_and_worker_audit_do_not_advance_stock_rng(patch, tmp_path):
    x, seg = patch
    np.random.seed(7)
    state = np.random.get_state()
    transform = aug.BoundedAppearanceTransform(aug.policy("CT"), "CONTROL", 20261008, tmp_path)
    result = transform(image=x, segmentation=seg)
    assert torch.equal(result["image"], x)
    current = np.random.get_state()
    assert np.array_equal(state[1], current[1]) and state[2:] == current[2:]
    rows = [json.loads(line) for p in tmp_path.glob("*.jsonl") for line in p.read_text().splitlines()]
    assert len(rows) == 1 and not rows[0]["actually_applied"]
    assert rows[0]["labels_sha256_before"] == rows[0]["labels_sha256_after"]


def test_real_stock_transform_hook_keeps_validation_unchanged():
    transforms = nnUNetTrainer.get_training_transforms([4, 24, 24], 0, None, None, True, use_mask_for_norm=[False])
    original = list(transforms.transforms)
    runtime.install_transform(transforms, aug.policy("MRI"), "APPEARANCE", None)
    names = [type(t).__name__ for t in transforms.transforms]
    index = names.index("BoundedAppearanceTransform")
    assert index == names.index("Convert2DTo3DTransform") + 1
    assert transforms.transforms[:index] + transforms.transforms[index + 1:] == original
    image = torch.randn(1, 4, 24, 24)
    result = transforms(image=image, segmentation=torch.zeros_like(image, dtype=torch.int16))
    assert result["image"].shape == image.shape and torch.isfinite(result["image"]).all()
    assert "BoundedAppearanceTransform" not in [type(t).__name__ for t in nnUNetTrainer.get_validation_transforms(None).transforms]


def test_real_blosc_loader_and_cpu_gradient_step(tmp_path):
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
    from nnunetv2.utilities.label_handling.label_handling import LabelManager
    image = np.random.default_rng(1).normal(size=(1, 6, 28, 28)).astype(np.float32)
    seg = np.zeros(image.shape, dtype=np.int16)
    seg[:, 1:5, 8:20, 8:20] = 1
    nnUNetDatasetBlosc2.save_case(image, seg, {"class_locations": {1: np.argwhere(seg == 1)}}, str(tmp_path / "train"))
    dataset = nnUNetDatasetBlosc2(str(tmp_path), ["train"])
    labels = LabelManager({"background": 0, "pancreas": 1}, regions_class_order=None)
    transforms = nnUNetTrainer.get_training_transforms([4, 24, 24], 0, None, None, True, use_mask_for_norm=[False])
    settings = aug.policy("MRI")
    settings["probability"] = 1.  # Force synthetic test coverage, NOT notebook policy.
    runtime.install_transform(transforms, settings, "APPEARANCE", tmp_path / "audit")
    loader = nnUNetDataLoader(dataset, 2, [4, 24, 24], [4, 24, 24], labels,
                             oversample_foreground_percent=.33, probabilistic_oversampling=False, transforms=transforms)
    batch = loader.generate_train_batch()
    assert batch["data"].shape == (2, 1, 4, 24, 24)
    assert set(torch.unique(batch["target"]).tolist()) <= {0, 1}
    net = torch.nn.Conv3d(1, 2, 1)
    loss = torch.nn.functional.cross_entropy(net(batch["data"]), batch["target"][:, 0].long())
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters())
    rows = [json.loads(line) for p in (tmp_path / "audit").glob("*.jsonl") for line in p.read_text().splitlines()]
    assert len(rows) == 2 and any(r["actually_applied"] for r in rows)


def evidence_fixture():
    selected = ["a", "b", "c"]
    workloads = dict(a=1, b=2, c=3)
    timing = dict(repeat_metrics_unchanged=True, cases=[dict(case_id=c, tile_count=workloads[c], cold_seconds=12., warm_seconds=10.) for c in selected])
    capacity = runtime.mri_inputs.project_capacity([60.] * 5, timing, workloads, selected, 100.)
    evidence = dict(status="APPEARANCE_SMOKE_EXECUTION_PASS", version=runtime.VERSION, mode="SMOKE", modality="CT",
                    arm="CONTROL", fold=2, seed=runtime.SEED, epochs=5, binding={"test": "binding"},
                    split=dict(train=["train"], val=selected), validated_cases=selected, workloads=workloads,
                    locked_cases_used=0, native_exports_verified=True, finite_training_verified=True,
                    augmentation_audit_verified=True, epoch_seconds=[60.] * 5, validation_timing=timing,
                    capacity=capacity, qc_index_sha256="q")
    review = dict(status="BOUNDED_APPEARANCE_SMOKE_REVIEW_PASS", reviewer="test reviewer", reviewed_at_utc="2026-10-18T00:00:00Z",
                  canonical_contract_sha256=hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                  qc_index_sha256="q", visual_qc_accepted=True, exports_independently_verified=True, duplicate_check_completed=True)
    quota = dict(source="official_kaggle_quota", account="test", checked_at_utc="2026-10-18T00:00:00Z", remaining_gpu_hours=30., reserved_active_gpu_hours=0.)
    return evidence, review, quota


def approve(evidence, review, quota):
    return runtime.validate_approval(evidence, review, evidence["binding"], evidence["split"], evidence["validated_cases"],
                                     evidence["workloads"], "CT", "CONTROL", quota, datetime(2026, 10, 18, 1, tzinfo=timezone.utc))


def test_new_approval_recomputes_capacity_and_accepts_exact_review():
    e, r, q = evidence_fixture()
    assert approve(e, r, q)["full_runtime_gate_pass"]


def test_one_case_scope_is_explicit_and_cannot_approve_full():
    e, r, q = evidence_fixture()
    scope = runtime.execution_scope("ONE_CASE", ["a", "b", "c"], e["split"])
    assert scope == dict(epochs=1, cases=["a"], status="APPEARANCE_ONE_CASE_EXECUTION_PASS")
    e.update(status=scope["status"], mode="ONE_CASE", epochs=1, validated_cases=["a"])
    with pytest.raises(ValueError, match="same-arm"):
        approve(e, r, q)
    notebook = builder.build("MRI", "APPEARANCE", "ONE_CASE")
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), namespace)
    assert not namespace["EXECUTE"] and namespace["RUN_MODE"] == "ONE_CASE"


def test_saved_smoke_activation_is_explicit_and_full_is_prohibited():
    import prepare_appearance_kaggle as staging
    for modality in ("CT", "MRI"):
        notebook = staging.activated_notebook(modality, "ONE_CASE", "APPEARANCE")
        assert staging.configuration(notebook) == dict(EXECUTE=True, MODALITY=modality, EXPERIMENT_ARM="APPEARANCE", RUN_MODE="ONE_CASE", FOLD=2, SEED=20261008)
    with pytest.raises(ValueError, match="cannot enable FULL"):
        staging.activated_notebook("CT", "FULL", "APPEARANCE")


def test_official_quota_snapshot_retains_days():
    if not (Path(__file__).resolve().parents[1] / 'scripts/submit_appearance_smoke.py').exists():
        pytest.skip("Requires a private capstone fixture or operational script")
    from datetime import timedelta
    from types import SimpleNamespace
    import submit_appearance_smoke as submit
    quota = SimpleNamespace(gpu_quota=SimpleNamespace(total_time_allowed=timedelta(hours=30),
                time_used=timedelta(0), time_reserved=timedelta(hours=2)), quota_refresh_time=datetime(2026, 10, 24, tzinfo=timezone.utc))
    snapshot = submit.normalized_quota(quota, "test")
    assert snapshot["remaining_gpu_hours"] == 30 and snapshot["reserved_active_gpu_hours"] == 2


@pytest.mark.parametrize("tamper", ["old_status", "capacity", "arm", "review", "quota", "reservation", "expired"])
def test_full_approval_guards(tamper):
    e, r, q = evidence_fixture()
    if tamper == "old_status": e["status"] = "MRI_Z_SMOKE_EXECUTION_PASS"
    if tamper == "capacity": e["capacity"]["projected_total_seconds"] = 1
    if tamper == "arm": e["arm"] = "APPEARANCE"
    if tamper == "review": r["visual_qc_accepted"] = False
    if tamper == "quota": q["remaining_gpu_hours"] = 0
    if tamper == "reservation": q["reserved_active_gpu_hours"] = 29
    if tamper == "expired": q["checked_at_utc"] = "2026-10-17T00:00:00Z"
    with pytest.raises(ValueError): approve(e, r, q)


@pytest.mark.parametrize("modality", ["CT", "MRI"])
def test_disabled_notebook_executes_without_install_io_or_training(modality):
    notebook = builder.build(modality)
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "disabled-notebook", "exec"), namespace)
    assert namespace["EXECUTE"] is False and namespace["RUN_MODE"] == "SMOKE"
    assert namespace["EXPERIMENT_ARM"] == "CONTROL"
    assert "subprocess" not in namespace and "OUTPUT" not in namespace
    assert notebook["nbformat"] == 4


def test_builder_rejects_full_without_new_evidence():
    with pytest.raises(ValueError, match="exact arm"):
        builder.build("MRI", "APPEARANCE", "FULL")


def export_fixture(tmp_path, empty=False):
    validation, references, output = [tmp_path / name for name in ("validation", "references", "output")]
    for path in (validation, references, output): path.mkdir()
    ref = np.zeros((8, 9, 10), dtype=np.uint8)
    ref[2:6, 2:7, 2:8] = 1
    pred = np.zeros_like(ref) if empty else ref.copy()
    affine = np.diag([1., 2., 3., 1.])
    for folder, array in ((validation, pred), (references, ref)):
        nib.save(nib.Nifti1Image(array, affine), folder / "a.nii.gz")
    native = pred.transpose(2, 1, 0)
    np.savez_compressed(validation / "a.npz", probabilities=np.stack([1 - native, native]).astype(np.float32))
    tp, fn = int(pred.sum()), int(ref.sum() - pred.sum())
    summary = dict(metric_per_case=[dict(prediction_file="a.nii.gz", metrics={"1": dict(TP=tp, FP=0, FN=fn, Dice=2 * tp / (2 * tp + fn))})])
    (validation / "summary.json").write_text(json.dumps(summary))
    return validation, references, output


@pytest.mark.parametrize("empty", [False, True])
def test_native_grid_metrics_and_empty_distance(tmp_path, empty):
    validation, references, output = export_fixture(tmp_path, empty)
    row = metrics.evaluate(validation, references, ["a"], output)[0]
    assert row["dice"] == (0 if empty else 1)
    assert row["hd95_mm"] == (float("inf") if empty else 0)
    assert row["empty_prediction"] == int(empty)


def test_corrupted_probability_map_is_rejected(tmp_path):
    validation, references, output = export_fixture(tmp_path)
    np.savez_compressed(validation / "a.npz", probabilities=np.zeros((2, 10, 9, 8)))
    with pytest.raises(ValueError, match="probability"):
        metrics.evaluate(validation, references, ["a"], output)


def test_historical_full_control_cannot_be_paired(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    for root in (a, b):
        (root / "experiment_contract.json").write_text(json.dumps(dict(status="MRI_Z_FULL_EXECUTION_PASS")))
    with pytest.raises(ValueError, match="fresh"):
        metrics.paired_report(a, b, tmp_path / "review")


def test_full_paired_report_preserves_every_case_and_tail(tmp_path):
    cases = [f"MCF_{i:04}" for i in range(100)]
    split = dict(train=[f"train_{i}" for i in range(200)], val=cases)
    common = dict(status="APPEARANCE_FULL_EXECUTION_PASS", mode="FULL", epochs=100,
                  version=runtime.VERSION, fold=2, seed=20261008, modality="MRI", split=split,
                  binding={"fixture_only": True}, initial_state_sha256="synthetic_start",
                  case_metadata={c: {"source": "MCF"} for c in cases}, empty_predictions=0)
    roots = []
    for arm, dice in (("CONTROL", .8), ("APPEARANCE", .81)):
        root = tmp_path / arm
        root.mkdir()
        table = [dict(case_id=c, reference_sha256=c, dice=dice, hd95_mm=4., fp_ml=2., fn_ml=3., precision=.8, recall=.8) for c in cases]
        metrics.write_csv(root / "case_metrics.csv", table)
        obj = dict(common, arm=arm, case_metrics_sha256=metrics.sha(root / "case_metrics.csv"))
        (root / "experiment_contract.json").write_text(json.dumps(obj))
        roots.append(root)
    summary = metrics.paired_report(*roots, tmp_path / "review")
    assert summary["cases"] == 100 and summary["harmed"] == 0
    assert summary["mean_dice_change"] == pytest.approx(.01)
    assert len(summary["fixed_control_bottom_decile"]["case_ids"]) == 10
    assert summary["source_macro_mean_dice_change"] == pytest.approx(.01)
    assert not summary["improvement_accepted"]
