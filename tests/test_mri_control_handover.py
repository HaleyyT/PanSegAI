"""Verify the handover adds explanations, not silent scientific changes."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_mri_z_notebook as original
import build_mri_control_handover as handover


def test_smoke_scientific_cells_are_exact_original_control():
    expected = original.build("SMOKE", "CONTROL")
    actual = handover.build()
    assert actual["cells"][1:] == expected["cells"]
    for cell in actual["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "matched-control", "exec")
    code = "\n".join("".join(c["source"]) for c in actual["cells"] if c["cell_type"] == "code")
    assert "EXPERIMENT_ARM = 'CONTROL'" in code
    assert "RUN_MODE = 'SMOKE'" in code


def test_full_cannot_bypass_its_own_smoke():
    with pytest.raises(ValueError, match="reviewed MRI smoke"):
        handover.build("FULL", available_gpu_hours=30)
    with pytest.raises(ValueError, match="reviewed MRI smoke"):
        handover.build("FULL", {"status": "MRI_Z_SMOKE_EXECUTION_PASS", "arm": "Z_ACQUISITION"}, 30)


def test_explanation_distinguishes_quicksave_and_real_improvement():
    text = "".join(handover.build()["cells"][0]["source"])
    assert "NOT a new improvement" in text
    assert "Quick Save does not train" in text
    assert "zero applied Z operators" in text
    assert "200 training cases" in text


def test_saved_operation_never_submits_full_training():
    if not (Path(__file__).resolve().parents[1] / 'scripts/submit_mri_control_handover.py').exists():
        pytest.skip("Requires a private capstone fixture or operational script")
    import ast
    path = Path(__file__).resolve().parents[1] / "scripts/submit_mri_control_handover.py"
    tree = ast.parse(path.read_text())
    choices = [node for node in ast.walk(tree) if isinstance(node, ast.IfExp)
               and isinstance(node.body, ast.Attribute)
               and node.body.attr == "SAVE_AND_RUN_ALL"]
    assert len(choices) == 1
    assert ast.unparse(choices[0].test) == "mode == 'SMOKE'"
    assert choices[0].orelse.attr == "QUICK_SAVE"
