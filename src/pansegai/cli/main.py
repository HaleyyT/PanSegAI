"""Command-line interface for PanSegAI inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from pansegai.inference.backends import TotalSegmentatorBackend
from pansegai.inference.runner import run_inference


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(prog="pansegai", description="PanSegAI pancreas segmentation tooling.",)
    commands = parser.add_subparsers(dest="command", required=True)

    infer = commands.add_parser("infer", help="Segment the pancreas in a 3D CT NIfTI image.", description="Run pancreas segmentation using a selected inference backend.", formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    infer.add_argument("--input", type=Path, required=True, help="Input CT image (.nii or .nii.gz).",)
    infer.add_argument("--output", type=Path, required=True, help="Output binary mask (.nii or .nii.gz), with run JSON saved alongside it.",)
    infer.add_argument("--backend", choices=["totalsegmentator"], default="totalsegmentator", help="Segmentation backend using pretrained weights.",)
    infer.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Execution device.",)
    infer.add_argument("--fast", action="store_true", help="Use TotalSegmentator's faster, lower-resolution model.",)
    infer.add_argument("--overwrite", action="store_true", help="Replace an existing mask and run JSON.",)
    return parser


def _run_infer(arguments: argparse.Namespace) -> int:
    backend = TotalSegmentatorBackend(fast=arguments.fast)

    try:
        artifacts = run_inference(arguments.input, arguments.output, backend=backend, device=arguments.device, overwrite=arguments.overwrite,)

    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("Inference completed successfully.")
    print(f"Mask: {artifacts.mask_path}")
    print(f"Metadata: {artifacts.metadata_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the PanSegAI command-line interface."""
    parser = build_parser()
    arguments = parser.parse_args(argv)

    if (arguments.command == "infer"):
        return _run_infer(arguments)

    parser.error(f"Unknown command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())