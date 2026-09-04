"""Command-line interface for PanSegAI inference."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI without importing inference backends."""
    parser = argparse.ArgumentParser(prog="pansegai", description="PanSegAI pancreas segmentation tooling.",)
    commands = parser.add_subparsers(dest="command", required=True)

    infer = commands.add_parser("infer", help="Segment the pancreas in a 3D CT NIfTI image.", description="Run pancreas segmentation using a selected inference backend.", formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    infer.add_argument("--input", type=Path, required=True, help="Input CT image (.nii or .nii.gz).",)
    infer.add_argument("--output", required=True, help="Output binary mask (.nii or .nii.gz), with run JSON alongside it.",)
    infer.add_argument("--backend", choices=["totalsegmentator"], default="totalsegmentator", help="Segmentation backend; totalsegmentator uses pretrained weights.",)
    infer.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Execution device.",)
    infer.add_argument("--fast", action="store_true", help="Use TotalSegmentator's faster, lower-resolution model.",)
    infer.add_argument("--overwrite", action="store_true", help="Allow replacement of an existing output mask and its run JSON.",)
    return parser