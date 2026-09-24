"""Command-line interface for PanSegAI inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from pansegai.inference.backends import TotalSegmentatorBackend
from pansegai.cli import review
from pansegai.inference.runner import run_inference
from pansegai.visualization import slices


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

    visualize = commands.add_parser("visualize", help="Save one slice of a scan, a mask, or both together.", description="Render a scan-only, mask-only or scan+mask overlay PNG for a single slice. Pass --interactive to keep choosing slices from the terminal.", formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    visualize.add_argument("--image", type=Path, required=True, help="CT/MRI scan (.nii or .nii.gz).",)
    visualize.add_argument("--mask", type=Path, help="Binary 0/1 mask on the same grid as --image (.nii or .nii.gz), e.g. from 'pansegai infer'.",)
    visualize.add_argument("--axis", choices=list(slices.AXES), default="axial", help="Plane to slice through.",)
    visualize.add_argument("--slice", type=int, help="Slice index. Defaults to the middle slice.",)
    visualize.add_argument("--mode", choices=list(slices.MODES), help="What to render. Defaults to 'overlay' if --mask is given, else 'scan'.",)
    visualize.add_argument("--output", type=Path, required=True, help="PNG path to save.",)
    visualize.add_argument("--interactive", action="store_true", help="Keep prompting for a new slice, plane or mode until you quit.",)

    commands.add_parser("review", help="Step-by-step guided walkthrough (uses the bundled sample result).", description="Interactive walkthrough: choose a scan, mask, plane and slice, save the mask as NIfTI or PNG, then optionally save a visualisation. Live segmentation isn't connected yet, so the saved results come from the bundled sample files.",)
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


def _render_and_save(scan_data: object, mask_data: object, axis: str, index: int, mode: str, output: Path,) -> None:
    scan_plane = slices.extract_slice(scan_data, axis, index) if (scan_data is not None) else None
    mask_plane = slices.extract_slice(mask_data, axis, index) if (mask_data is not None) else None
    rgb = slices.render_slice(scan_plane, mask_plane, mode=mode)
    slices.save_slice(rgb, output)


def _run_interactive(scan_data: object, mask_data: object, axis: str, index: int, mode: str, output: Path,) -> int:
    print("Interactive mode. Commands:")
    print("  <number>                 jump to that slice")
    print("  axial|coronal|sagittal   switch plane (recentres on the middle slice)")
    print("  scan|mask|overlay        switch what is rendered")
    print("  q                        quit")

    while True:
        count = slices.slice_count(scan_data.shape, axis)

        try:
            _render_and_save(scan_data, mask_data, axis, index, mode, output)
            print(f"[{axis} {index + 1}/{count}, {mode}] saved to {output}")

        except ValueError as exc:
            print(f"error: {exc}")

        try:
            raw = input("> ").strip()

        except EOFError:
            print()
            return 0

        if not raw:
            continue

        if raw in {"q", "quit", "exit"}:
            return 0

        if raw in slices.AXES:
            axis = raw
            index = slices.middle_slice(scan_data.shape, axis)
            continue

        if raw in slices.MODES:
            if ((raw != "scan") and (mask_data is None)):
                print(f"'{raw}' needs a mask; pass --mask to enable it.")
                continue
            mode = raw
            continue

        try:
            candidate = int(raw)

        except ValueError:
            print("Enter a slice number, a plane name, a mode name, or 'q'.")
            continue

        if not (0 <= candidate < count):
            print(f"Slice must be between 0 and {count - 1}.")
            continue

        index = candidate


def _run_visualize(arguments: argparse.Namespace) -> int:
    try:
        scan_image, scan_data = slices.load_scan(arguments.image)

    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    mask_data = None
    if arguments.mask is not None:
        try:
            mask_data = slices.load_mask(arguments.mask, reference=scan_image)

        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    mode = arguments.mode or ("overlay" if (mask_data is not None) else "scan")
    if ((mode != "scan") and (mask_data is None)):
        print(f"error: --mode {mode} requires --mask.", file=sys.stderr)
        return 2

    axis = arguments.axis
    index = (arguments.slice if (arguments.slice is not None) else slices.middle_slice(scan_data.shape, axis))

    if arguments.interactive:
        return _run_interactive(scan_data, mask_data, axis, index, mode, arguments.output)

    try:
        _render_and_save(scan_data, mask_data, axis, index, mode, arguments.output)

    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    count = slices.slice_count(scan_data.shape, axis)
    print(f"Saved {axis} slice {index + 1}/{count} ({mode}) to {arguments.output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the PanSegAI command-line interface."""
    parser = build_parser()
    arguments = parser.parse_args(argv)

    if (arguments.command == "infer"):
        return _run_infer(arguments)

    if (arguments.command == "visualize"):
        return _run_visualize(arguments)

    if (arguments.command == "review"):
        return review.run()

    parser.error(f"Unknown command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())