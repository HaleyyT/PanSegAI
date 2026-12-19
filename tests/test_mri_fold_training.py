import importlib.util
import ast
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mri_fold", ROOT / "scripts/run_mri_fold_training.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def test_budget_projection_has_headroom():
    assert worker.budget_projection(100, 10, 100) == 17900
    assert worker.budget_projection(250, 30, 100) > 30600


def test_smoke_preprocessing_rejected():
    with pytest.raises(ValueError, match="preprocessing"):
        worker.verify_contract({"status": "SMOKE_PREPROCESSING_COMPLETE"}, "hash", ["a", "b"], [], "2.8.1")


def test_wrong_hash_and_leakage_rejected():
    splits = [{"train": ["a"], "val": ["b"]}]
    contract = dict(status="PREPROCESSING_COMPLETE", protocol_manifest_sha256="hash", case_ids=["a", "b"], splits=splits, nnunet_version="2.8.1", source_verified=True)
    worker.verify_contract(contract, "hash", ["a", "b"], splits, "2.8.1")
    with pytest.raises(ValueError):
        worker.verify_contract(contract, "wrong", ["a", "b"], splits, "2.8.1")
    splits[0]["train"].append("b")
    with pytest.raises(ValueError, match="membership"):
        worker.verify_contract(contract, "hash", ["a", "b"], splits, "2.8.1")


def test_generated_notebooks_compile_and_embed_current_worker():
    notebooks = sorted((ROOT / "notebooks").glob("04-0[456]_mri_protocol*_v2.ipynb"))
    if not notebooks:
        pytest.skip("Requires the original generated experiment notebooks")
    assert len(notebooks) == 3
    for fold, path in enumerate(notebooks):
        notebook = json.loads(path.read_text())
        source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
        tree = ast.parse(source)
        assignments = {node.targets[0].id: ast.literal_eval(node.value)
                       for node in tree.body if isinstance(node, ast.Assign)
                       and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id in {"WORKER_SOURCE", "FOLD_TO_TRAIN", "RUN_MODE"}}
        assert assignments["FOLD_TO_TRAIN"] == fold
        assert assignments["RUN_MODE"] in {"SMOKE", "FULL"}
        assert assignments["WORKER_SOURCE"] == (ROOT / "scripts/run_mri_fold_training.py").read_text()
