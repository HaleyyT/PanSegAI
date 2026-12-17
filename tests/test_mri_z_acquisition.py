"""Real crop/transform tests and synthetic gates; not a claim of GPU performance."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="Install the nnunet extra for CPU acquisition tests")
pytest.importorskip("nnunetv2", reason="Install the nnunet extra for pinned acquisition-loader tests")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mri_z_acquisition as op
import mri_z_runtime as run
import mri_z_analysis as analysis
import build_mri_z_notebook as builder


def policy():
    return op.derive_policy({"a": [4., 1., 1.], "b": [7.7, 1., 1.], "c": [8., 1., 1.]},
                            ["a", "b", "c"], [4.4, 1., 1.])


def test_bounds_use_exact_training_ids_and_valid_axis():
    p = policy()
    assert p["cap_mm"] == pytest.approx(7.94)
    assert p["probability"] == .15
    with pytest.raises(ValueError):
        op.derive_policy({"a": [4., 1., 1.]}, ["a", "b"], [4.4, 1., 1.])
    with pytest.raises(ValueError):
        op.native_spacing({"spacing": [4, 1, 1]}, [2, 1, 0])
    with pytest.raises(ValueError):
        op.native_spacing({"spacing": [float("nan"), 1, 1]}, [0, 1, 2])


def test_coarse_cases_skip_and_parameters_are_bounded_replayable():
    p = policy()
    assert not op.parameters(p, 10.4, np.random.default_rng(1), force=True)["applied"]
    first = op.parameters(p, 4.0, np.random.default_rng(1), force=True)
    assert first == op.parameters(p, 4.0, np.random.default_rng(1), force=True)
    assert 4.4 <= first["target_mm"] <= min(1.5 * 4.4, p["cap_mm"])
    assert 0 <= first["sigma_voxels"] <= .75
    assert 0 <= first["phase_mm"] < first["target_mm"]


@pytest.mark.parametrize("lo,hi", [(4, 15), (0, 10), (-3, 10), (12, 23)])
def test_constant_shape_and_true_boundary_padding(lo, hi):
    data = np.full((1, 20, 8, 9), 3., dtype=np.float32)
    bbox = [[lo, hi], [1, 7], [2, 8]]
    params = op.parameters(policy(), 4., np.random.default_rng(9), force=True)
    out = op.acquire_patch(data, bbox, params)
    assert out.shape == (1, hi-lo, 6, 6)
    z = np.arange(lo, hi)
    assert np.allclose(out[:, (z >= 0) & (z < 20)], 3.)
    assert np.all(out[:, (z < 0) | (z >= 20)] == 0)
    assert np.all(data == 3.)


def test_coordinate_ramp_has_no_interior_shift_or_xy_resampling():
    z = np.arange(40, dtype=np.float32).reshape(1, 40, 1, 1)
    x = np.arange(9, dtype=np.float32).reshape(1, 1, 1, 9)
    data = np.broadcast_to(z + 10*x, (1, 40, 8, 9)).copy()
    bbox = [[10, 30], [1, 7], [1, 8]]
    params = op.parameters(policy(), 4., np.random.default_rng(2), force=True)
    out = op.acquire_patch(data, bbox, params)
    assert np.allclose(out, data[:, 10:30, 1:7, 1:8], atol=2e-5)


def test_true_halo_not_patch_edge_reflection():
    data = np.zeros((1, 40, 6, 6), dtype=np.float32)
    data[:, 9] = 10  # A real neighbour just OUTSIDE the crop must influence it.
    bbox = [[10, 25], [0, 6], [0, 6]]
    params = dict(applied=True, target_mm=6.6, base_mm=4.4, grid_mm=4.4,
                  sigma_voxels=.7, phase_mm=0., halo_slices=4)
    out = op.acquire_patch(data, bbox, params)
    assert out[:, 0].max() > 0
    assert np.all(data[:, 10:25] == 0)


def test_image_only_transform_preserves_segmentation_and_stock_rng(tmp_path):
    p = policy()
    data = np.random.default_rng(1).normal(size=(1, 20, 12, 13)).astype(np.float32)
    bbox = [[3, 15], [1, 11], [1, 12]]
    image = torch.from_numpy(data[:, 3:15, 1:11, 1:12].copy())
    seg = torch.zeros_like(image, dtype=torch.int16)
    seg[:, 3:8, 2:5, 3:6] = 1
    before = seg.clone()
    op.CONTEXT.value = {"case_id": "a", "data": data, "spacing": [4., 1., 1.], "bbox": bbox}
    for arm in ("Z_ACQUISITION", "CONTROL"):
        transform = op.SourceHaloZTransform(p, arm, 20261008, tmp_path / arm)
        np.random.seed(42)
        state = np.random.get_state()
        result = transform(image=image, segmentation=seg)
        now = np.random.get_state()
        assert result["segmentation"] is seg and torch.equal(seg, before)
        assert np.array_equal(state[1], now[1]) and state[2:] == now[2:]
        assert result["image"].shape == image.shape
    op.CONTEXT.value["case_id"] = "heldout"
    with pytest.raises(ValueError):
        transform(image=image, segmentation=seg)


def test_real_blosc2_dataloader_with_training_transform(tmp_path):
    import blosc2
    import pickle
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    from nnunetv2.utilities.label_handling.label_handling import LabelManager
    data = np.ones((1, 20, 20, 20), dtype=np.float32)
    seg = np.zeros_like(data, dtype=np.int8)
    seg[:, 4:13, 4:13, 4:13] = 1
    blosc2.asarray(data, urlpath=str(tmp_path / "a.b2nd"), mode="w")
    blosc2.asarray(seg, urlpath=str(tmp_path / "a_seg.b2nd"), mode="w")
    with (tmp_path / "a.pkl").open("wb") as handle:
        pickle.dump({"spacing": [4., 1., 1.], "class_locations": {1: np.argwhere(seg == 1)}}, handle)
    p = policy()
    dataset = op.ContextDataset(nnUNetDatasetBlosc2(str(tmp_path), ["a"]), p)
    transform = op.SourceHaloZTransform(p, "Z_ACQUISITION", 20261008, tmp_path / "audit")
    transform.policy = {**p, "probability": 1.}
    loader = op.ContextLoader(dataset, 2, (12, 12, 12), (12, 12, 12), LabelManager({"background": 0, "pancreas": 1}, None),
                             oversample_foreground_percent=.33, transforms=transform)
    batch = next(loader)
    assert tuple(batch["data"].shape) == (2, 1, 12, 12, 12)
    assert tuple(batch["target"].shape) == (2, 1, 12, 12, 12)
    assert torch.isfinite(batch["data"]).all()
    records = [json.loads(s) for p in (tmp_path / "audit").glob("*.jsonl") for s in p.read_text().splitlines()]
    assert len(records) == 2 and all(r["actually_applied"] for r in records)


def evidence():
    loads = {"a": 10, "b": 20, "c": 30, "d": 40}
    chosen = run.select_cases(loads, list(loads))
    timing = {"repeat_metrics_unchanged": True, "cases": [{"case_id": c, "tile_count": loads[c],
               "cold_seconds": loads[c]+30, "warm_seconds": loads[c]} for c in chosen]}
    epochs, setup = [250, 170, 175, 173, 174], 500.
    binding, split = {"scientific": "same"}, {"train": ["x"], "val": list(loads)}
    ev = dict(status="MRI_Z_SMOKE_EXECUTION_PASS", version=run.VERSION, mode="SMOKE", fold=2,
              arm="Z_ACQUISITION", seed=20261008, epochs=5, binding=binding, split=split,
              validated_cases=chosen, workloads=loads, locked_cases_used=0,
              native_exports_verified=True, finite_training_verified=True, augmentation_audit_verified=True,
              epoch_seconds=epochs, validation_timing=timing,
              capacity=run.project_capacity(epochs, timing, loads, chosen, setup))
    return ev, binding, split, chosen, loads


def test_capacity_and_approval_recompute_and_bind_everything():
    ev, binding, split, chosen, loads = evidence()
    cap = run.validate_approval(ev, binding, split, chosen, loads, "Z_ACQUISITION", 20261008)
    assert cap["training_allowance_seconds"] == 1.25 * (250 + 99*175)
    for field, value in [("seed", 0), ("arm", "CONTROL"), ("locked_cases_used", 1), ("native_exports_verified", False)]:
        changed = {**ev, field: value}
        with pytest.raises(ValueError):
            run.validate_approval(changed, binding, split, chosen, loads, "Z_ACQUISITION", 20261008)
    modified = copy.deepcopy(ev)
    modified["capacity"]["projected_total_seconds"] = 1
    with pytest.raises(ValueError):
        run.validate_approval(modified, binding, split, chosen, loads, "Z_ACQUISITION", 20261008)


def test_budget_failures_cannot_be_promoted():
    ev, binding, split, chosen, loads = evidence()
    with pytest.raises(ValueError):
        run.project_capacity([100, 100], ev["validation_timing"], loads, chosen, 1)
    cap = run.project_capacity([400]*5, ev["validation_timing"], loads, chosen, 100)
    assert not cap["full_runtime_gate_pass"]
    with pytest.raises(ValueError):
        builder.build("FULL", approval=ev, available_gpu_hours=100)
    for arm in ("Z_ACQUISITION", "CONTROL"):
        notebook = builder.build("SMOKE", arm)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "notebook", "exec")


def test_native_metrics_perfect_empty_and_affine_distances():
    ref = np.zeros((12, 12, 12), dtype=np.uint8)
    ref[4:8, 4:8, 4:8] = 1
    perfect = analysis.binary_metrics(ref, ref, np.eye(4))
    assert perfect["dice"] == 1 and perfect["hd95_mm"] == 0
    empty = analysis.binary_metrics(np.zeros_like(ref), ref, np.eye(4))
    assert empty["dice"] == 0 and empty["recall"] == 0 and empty["precision"] == 0
    assert empty["hd95_mm"] is None and empty["empty_prediction"] == 1
    shift = np.roll(ref, 1, axis=0)
    scaled = analysis.binary_metrics(shift, ref, np.diag([2., 2., 2., 1.]))
    unit = analysis.binary_metrics(shift, ref, np.eye(4))
    assert scaled["hd95_mm"] == pytest.approx(2 * unit["hd95_mm"])


def test_native_exports_verify_probability_axis_and_reject_bad_maps(tmp_path):
    import nibabel as nib
    folder = tmp_path / "preprocessed"
    refs = folder / "gt_segmentations"
    refs.mkdir(parents=True)
    validation = tmp_path / "validation"
    validation.mkdir()
    mask = np.zeros((6, 7, 8), dtype=np.uint8)  # NIfTI XYZ; NPZ reader uses ZYX.
    mask[2:4, 2:5, 2:6] = 1
    for path in (refs / "a.nii.gz", validation / "a.nii.gz"):
        nib.save(nib.Nifti1Image(mask, np.eye(4)), path)
    summary = {"metric_per_case": [{"prediction_file": "a.nii.gz", "metrics": {"1": {"TP": 24, "FP": 0, "FN": 0, "Dice": 1.}}}]}
    (validation / "summary.json").write_text(json.dumps(summary))
    probability = np.stack([1-mask.transpose(2, 1, 0), mask.transpose(2, 1, 0)]).astype(np.float32)
    np.savez_compressed(validation / "a.npz", probabilities=probability)
    assert run.inspect_exports(validation, folder, ["a"], tmp_path)[0]["dice"] == 1
    for bad in (np.full_like(probability, np.nan), probability[::-1], probability[:, :-1]):
        np.savez_compressed(validation / "a.npz", probabilities=bad)
        with pytest.raises(ValueError, match="probability"):
            run.inspect_exports(validation, folder, ["a"], tmp_path)


@pytest.mark.parametrize("changed", [False, True])
def test_final_validation_scope_repeats_and_restores_without_training(tmp_path, monkeypatch, changed):
    import nnunetv2.evaluation.evaluate_predictions as evaluator
    selected = ["a", "b", "c"]
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"selected_cases": selected, "workloads": {c: 4 for c in selected}}))
    monkeypatch.setenv("PANSEGAI_MRI_Z_MODE", "SMOKE")
    monkeypatch.setenv("PANSEGAI_MRI_Z_SELECTION", str(selection))
    monkeypatch.setenv("PANSEGAI_MRI_Z_TIMING", str(tmp_path / "timing.json"))
    trainer = object.__new__(run.PanSegAIMRIZAcquisition100)
    trainer.output_folder = str(tmp_path / "fold_2")
    Path(trainer.output_folder).mkdir()
    trainer.preprocessed_dataset_folder_base = str(tmp_path / "data")
    trainer.plans_manager = type("Plan", (), {"image_reader_writer_class": object})()
    trainer._final_case = None
    calls = []
    def fake_validation(self, probabilities):
        assert probabilities is True
        case = self._final_case
        calls.append(case)
        destination = Path(self.output_folder) / "validation"
        destination.mkdir()
        for suffix in (".nii.gz", ".npz", ".pkl"):
            (destination / (case + suffix)).write_bytes(b"synthetic")
        tp = 11 if changed and len(calls) == 2 else 10
        (destination / "summary.json").write_text(json.dumps({"metric_per_case": [{"metrics": {"1": {"TP": tp, "FP": 2, "FN": 3, "Dice": .8}}}]}))
    monkeypatch.setattr(run.nnUNetTrainer, "perform_actual_validation", fake_validation)
    monkeypatch.setattr(evaluator, "compute_metrics_on_folder", lambda *args, **kwargs: None)
    if changed:
        with pytest.raises(ValueError, match="confusion"):
            trainer.perform_actual_validation()
    else:
        trainer.perform_actual_validation()
        assert calls == ["a", "a", "b", "b", "c", "c"]
        assert json.loads((tmp_path / "timing.json").read_text())["repeat_metrics_unchanged"]
    assert trainer._final_case is None and trainer.output_folder == str(tmp_path / "fold_2")


def test_all_online_validation_cases_retained_until_final_smoke_case(monkeypatch):
    trainer = object.__new__(run.PanSegAIMRIZAcquisition100)
    trainer._final_case = None
    monkeypatch.setattr(run.nnUNetTrainer, "do_split", lambda self: (["train"], ["a", "b", "c"]))
    assert trainer.do_split()[1] == ["a", "b", "c"]
    trainer._final_case = "b"
    assert trainer.do_split()[1] == ["b"]
    trainer._final_case = "train"
    with pytest.raises(ValueError):
        trainer.do_split()


def test_full_builder_requires_fresh_code_evidence_and_verified_quota():
    import hashlib
    ev, binding, split, chosen, loads = evidence()
    ev["binding"] = {key: hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest()
                     for key, name in [("runtime_sha256", "mri_z_runtime.py"), ("operator_sha256", "mri_z_acquisition.py"), ("analysis_sha256", "mri_z_analysis.py")]}
    with pytest.raises(ValueError, match="quota"):
        builder.build("FULL", approval=ev)
    with pytest.raises(ValueError, match="quota"):
        builder.build("FULL", approval=ev, available_gpu_hours=.1)
    notebook = builder.build("FULL", approval=ev, available_gpu_hours=30)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "full", "exec")


def test_portable_project_imports_exist_in_actual_original_workflow_archive():
    import ast
    import zipfile
    archive = ROOT / "data/kaggle_uploads/mri_portable_runtime_v2_kaggle_fix1/pansegai_mri_t2_workflow_code_v2.zip"
    if not archive.is_file():
        pytest.skip("Original private Kaggle workflow archive is not distributed in Git")
    with zipfile.ZipFile(archive) as handle:
        members = handle.namelist()
    shipped = {name.removesuffix(".py").split("scripts/")[-1].replace("/", ".") for name in members if "scripts/" in name and name.endswith(".py")}
    shipped |= {name.removesuffix(".py").split("src/")[-1].replace("/", ".") for name in members if "src/" in name and name.endswith(".py")}
    shipped |= {name.removesuffix(".py") for name in builder.MODULES}
    for filename in builder.MODULES:
        tree = ast.parse((ROOT / "scripts" / filename).read_text())
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        for module in imports:
            if module.startswith(("run_mri_", "pansegai.", "mri_z_")):
                assert module in shipped, f"Unshipped Kaggle dependency: {module}"
    assert "run_mri_fold_training" not in shipped  # Reproduces the original packaging gap.


def test_selfcontained_preprocessing_gate_rejects_smoke_and_leakage():
    splits = [{"train": ["a"], "val": ["b"]}]
    contract = dict(status="PREPROCESSING_COMPLETE", protocol_manifest_sha256="hash", case_ids=["a", "b"],
                    splits=splits, nnunet_version="2.8.1", source_verified=True)
    run.verify_preprocessing_contract(contract, "hash", {"a", "b"}, splits, "2.8.1")
    with pytest.raises(ValueError):
        run.verify_preprocessing_contract({**contract, "status": "SMOKE_PREPROCESSING_COMPLETE"}, "hash", {"a", "b"}, splits, "2.8.1")
    with pytest.raises(ValueError):
        run.verify_preprocessing_contract(contract, "wrong", {"a", "b"}, splits, "2.8.1")
    leak = [{"train": ["a", "b"], "val": ["b"]}]
    with pytest.raises(ValueError, match="membership"):
        run.verify_preprocessing_contract({**contract, "splits": leak}, "hash", {"a", "b"}, leak, "2.8.1")
