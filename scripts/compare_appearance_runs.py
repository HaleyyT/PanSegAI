"""Local entry point using the same agreed evaluator as embedded notebooks."""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    # Bind the frozen standalone import to the exact repository evaluator.
    from pansegai.evaluation import generalisation
    sys.modules["pansegai_generalisation_frozen"] = generalisation
    runpy.run_path(str(Path(__file__).with_name("appearance_evaluation.py")), run_name="__main__")
