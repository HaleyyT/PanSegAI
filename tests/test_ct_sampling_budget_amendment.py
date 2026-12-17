"""Budget-only admission tests; none claim full GPU training or improvement."""
import copy
import hashlib
import json
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("torch", reason="Install the nnunet extra for CPU experiment-runtime tests")
pytest.importorskip("nnunetv2", reason="Install the nnunet extra for pinned budget-runtime tests")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ct_sampling_budget_amendment as budget
import build_ct_sampling_full_budget11_notebook as builder


def fixture(tmp_path):
    """Synthetic 149/74 fold and five epochs with a 10-to-11-hour projection."""
    r = budget.runtime
    workloads = {f"case_{n:03d}": 80 for n in range(74)}
    workloads["case_073"] = 225
    selected = r.select_timing_cases(workloads, list(workloads))
    timing = dict(repeat_metrics_unchanged=True, cases=[
        dict(case_id=c, tile_count=workloads[c], cold_seconds=workloads[c]*1.1+20,
             warm_seconds=workloads[c]*1.1) for c in selected])
    epochs = [294.22, 198.1, 191.05, 186.78, 185.88]
    split = dict(train=[f"train_{n:03d}" for n in range(149)], val=list(workloads))
    binding = dict(code="synthetic", gpu="Tesla T4", seed=20261008)
    e = dict(status="TIMING_PILOT_EXECUTION_PASS", version=r.VERSION, mode="TIMING",
             fold=2, arm="SAMPLING", seed=20261008, epochs=5, binding=binding,
             split=split, validated_cases=selected, workloads=workloads,
             locked_cases_used=0, prediction_geometry_and_metrics_verified=True,
             native_probabilities_verified=True, epoch_seconds=epochs,
             validation_timing=timing,
             capacity=r.capacity_projection(epochs, timing, workloads, selected, 451))
    assert 36000 < e["capacity"]["projected_total_seconds"] < 39600
    approval = tmp_path / "original.json"
    approval.write_text(json.dumps(e, indent=2) + "\n")
    amendment = dict(version=budget.VERSION, original_budget_seconds=36000,
                     approved_budget_seconds=39600, pilot_saved_version=3,
                     human_authorised=True, fold=2, arm="SAMPLING", seed=20261008,
                     scientific_sources_sha256=budget.PILOT_SOURCES,
                     pilot_contract_sha256=hashlib.sha256(approval.read_bytes()).hexdigest(),
                     budget_launcher_sha256=budget.runtime.integrity.file_hash(budget.__file__))
    amended = tmp_path / "amendment.json"
    amended.write_text(json.dumps(amendment))
    return e, amendment, approval, amended


def admit(e, a, binding=None):
    return budget.validate_amended_approval(e, binding or e["binding"], e["split"],
            e["validated_cases"], e["workloads"], 20261008, amendment=a)


def test_amendment_preserves_original_failed_flag_and_measured_projection(tmp_path):
    e, a, path, _ = fixture(tmp_path)
    original = copy.deepcopy(e)
    original_bytes = path.read_bytes()
    with pytest.raises(ValueError, match="10h"):
        budget.ORIGINAL_VALIDATE(e, e["binding"], e["split"], e["validated_cases"], e["workloads"], 20261008)
    result = admit(e, a)
    assert result["amended_budget_gate_pass"]
    assert result["original_capacity"] == original["capacity"]
    assert e == original and path.read_bytes() == original_bytes
    assert e["capacity"]["full_runtime_gate_pass"] is False
    assert budget.runtime.TOTAL_BUDGET_SECONDS == 36000


@pytest.mark.parametrize("key,value", [("human_authorised", False), ("approved_budget_seconds", 43200),
                                      ("original_budget_seconds", 37822)])
def test_budget_not_inferred_from_a_forged_gate_or_missing_authorisation(tmp_path, key, value):
    e, a, *_ = fixture(tmp_path)
    a[key] = value
    with pytest.raises(ValueError):
        admit(e, a)


@pytest.mark.parametrize("change", ["code", "gpu", "seed", "split", "repeat", "timing", "flag", "scope"])
def test_original_scientific_and_integrity_rejections_remain(tmp_path, change):
    e, a, *_ = fixture(tmp_path)
    binding = copy.deepcopy(e["binding"])
    if change in ("code", "gpu"):
        binding[change] = "changed"
    elif change == "seed":
        e["seed"] += 1
    elif change == "split":
        e["split"] = {"train": [], "val": []}
    elif change == "repeat":
        e["validation_timing"]["repeat_metrics_unchanged"] = False
    elif change == "timing":
        e["capacity"]["projected_total_seconds"] = 1
    elif change == "flag":
        e["capacity"]["full_runtime_gate_pass"] = True
    elif change == "scope":
        e["epochs"] = 2
    with pytest.raises(ValueError):
        admit(e, a, binding)
    assert budget.runtime.TOTAL_BUDGET_SECONDS == 36000


def test_projection_above_11_hours_still_rejected(tmp_path):
    e, a, *_ = fixture(tmp_path)
    e["epoch_seconds"][1] = 230
    e["capacity"] = budget.runtime.capacity_projection(e["epoch_seconds"], e["validation_timing"],
                         e["workloads"], e["validated_cases"], 451)
    with pytest.raises(ValueError, match="11-hour"):
        admit(e, a)


def test_exact_contract_and_launcher_are_bound(tmp_path):
    _, a, path, _ = fixture(tmp_path)
    budget.check_amendment(a, path)
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="contract changed"):
        budget.check_amendment(a, path)


def test_builder_preserves_exact_pilot_json_and_all_scientific_modules(tmp_path):
    _, _, path, amended = fixture(tmp_path)
    notebook, admission = builder.build(path, amended)
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert "RUN_MODE = 'FULL'" in code[0]
    namespace = {}
    exec(code[0], namespace)
    assert namespace["TIMING_APPROVAL_JSON"].encode() == path.read_bytes()
    module_cell = next(s for s in code if "sources = " in s)
    # Inspect literal source dictionary without executing filesystem writes.
    import ast
    values = next(n.value for n in ast.parse(module_cell).body
                  if isinstance(n, ast.Assign) and n.targets[0].id == "sources")
    embedded = ast.literal_eval(values)
    assert {n:hashlib.sha256(s.encode()).hexdigest() for n,s in embedded.items()} == budget.PILOT_SOURCES
    execute = code[-1]
    assert 'ct_sampling_budget_amendment.py' in execute
    assert '--budget-amendment' in execute
    assert 'approval_path.write_text(TIMING_APPROVAL_JSON, encoding="utf-8", newline="")' in execute
    assert admission["approved_budget_seconds"] == 39600
    for s in code:
        compile(s, "amended-full-notebook", "exec")


def test_full_failure_restores_budget_validator_and_cancels_alarm(tmp_path, monkeypatch):
    _, a, path, _ = fixture(tmp_path)
    args = SimpleNamespace(mode="FULL", fold=2, arm="SAMPLING", seed=20261008,
                           approval=path, notebook_setup_seconds=50, output_created=False)
    monkeypatch.setattr(budget.runtime, "run", lambda args: (_ for _ in ()).throw(RuntimeError("synthetic")))
    # This unit test verifies orchestration; no real process alarm is needed.
    # SIGALRM is absent on Windows. Keep the POSIX worker itself unchanged.
    handlers, timers = {}, []
    fake_signals = SimpleNamespace(SIGTERM=15, SIGALRM=14, ITIMER_REAL=0,
        signal=lambda number, handler: handlers.update({number: handler}),
        setitimer=lambda kind, seconds: timers.append((kind, seconds)))
    monkeypatch.setattr(budget, 'signal', fake_signals)
    with pytest.raises(RuntimeError, match="synthetic"):
        budget.run_full(args, a)
    assert budget.runtime.TOTAL_BUDGET_SECONDS == 36000
    assert budget.runtime.validate_approval is budget.ORIGINAL_VALIDATE
    assert set(handlers) == {fake_signals.SIGTERM, fake_signals.SIGALRM}
    assert timers == [(fake_signals.ITIMER_REAL, budget.APPROVED_BUDGET - args.notebook_setup_seconds),
                      (fake_signals.ITIMER_REAL, 0)]


def test_quota_requires_both_jobs_and_margin():
    d = budget.quota_decision(24.93, True)
    assert d["required_total_gpu_hours"] == 46 and not d["resource_gate_pass"]
    assert budget.quota_decision(24, False)["resource_gate_pass"]
    assert not budget.quota_decision(23.99, False)["resource_gate_pass"]
    with pytest.raises(ValueError):
        budget.quota_decision(float("nan"), False)
