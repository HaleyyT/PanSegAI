"""Command-line interface for PanSegAI inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from pansegai.inference.backends import NnUNetBackend, TotalSegmentatorBackend
from pansegai.inference.demo import run_demo
from pansegai.inference.model_bundle import load_and_validate_model_bundle, resolve_oof_case, sha256_file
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
    infer.add_argument("--backend", choices=["totalsegmentator", "nnunet"], default="totalsegmentator", help="Segmentation backend.",)
    infer.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Execution device.",)
    infer.add_argument("--fast", action="store_true", help="Use TotalSegmentator's faster, lower-resolution model.",)
    infer.add_argument("--overwrite", action="store_true", help="Replace an existing mask and run JSON.",)
    _add_nnunet_arguments(infer)

    demo = commands.add_parser(
        "demo",
        help="Run a leakage-safe nnU-Net development OOF demonstration.",
        description="Create a mask, metrics, multi-slice overlays and a zipped evidence pack.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    demo.add_argument("--input", type=Path, required=True, help="Input CT image (.nii or .nii.gz).")
    demo.add_argument("--reference", type=Path, required=True, help="Derived binary parenchyma reference mask.")
    demo.add_argument("--output-dir", type=Path, required=True, help="New directory for the complete demo evidence pack.")
    demo.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="Execution device.")
    _add_nnunet_arguments(demo)

    serve = commands.add_parser(
        "serve",
        help="Run the local browser demonstration.",
        description="Serve the thin web UI over the validated nnU-Net OOF pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    serve.add_argument("--model-bundle", type=Path, help="Validated model_bundle.json.")
    serve.add_argument("--split-manifest", type=Path, help="Matching split manifest CSV.")
    serve.add_argument("--output-root", type=Path, default=Path("demo_outputs"), help="Directory for completed evidence packs.")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address. Keep localhost unless network access is required.")
    serve.add_argument("--port", type=int, default=8000, help="HTTP port.")

    visualize = commands.add_parser("visualize", help="Save one slice of a scan, a mask, or both together.", description="Render a scan-only, mask-only or scan+mask overlay PNG for a single slice. Pass --interactive to keep choosing slices from the terminal.", formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    visualize.add_argument("--image", type=Path, required=True, help="CT/MRI scan (.nii or .nii.gz).",)
    visualize.add_argument("--mask", type=Path, help="Binary 0/1 mask on the same grid as --image (.nii or .nii.gz), e.g. from 'pansegai infer'.",)
    visualize.add_argument("--axis", choices=list(slices.AXES), default="axial", help="Plane to slice through.",)
    visualize.add_argument("--slice", type=int, help="Slice index. Defaults to the middle slice.",)
    visualize.add_argument("--mode", choices=list(slices.MODES), help="What to render. Defaults to 'overlay' if --mask is given, else 'scan'.",)
    visualize.add_argument("--output", type=Path, required=True, help="PNG path to save.",)
    visualize.add_argument("--interactive", action="store_true", help="Keep prompting for a new slice, plane or mode until you quit.",)

    commands.add_parser("review", help="Step-by-step guided walkthrough (uses the bundled sample result).", description="Interactive walkthrough: choose a scan, choose a plane and slice, save the generated mask (.nii.gz) to a folder, then optionally save mask-only or scan+mask overlay pictures there. Live segmentation isn't connected yet, so the mask and pictures come from the bundled sample files.",)
    return parser


def _add_nnunet_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--case-id", help="Case ID exactly as recorded in the split manifest.")
    parser.add_argument("--split-manifest", type=Path, help="Authoritative/candidate CT split manifest CSV.")
    parser.add_argument("--model-bundle", type=Path, help="Validated model_bundle.json exported with nnU-Net results.")
    parser.add_argument("--fold", choices=["auto", "0", "1", "2"], default="auto", help="OOF fold; auto is required for normal use.")


def _build_nnunet_backend(arguments: argparse.Namespace) -> NnUNetBackend:
    missing = [
        option for option, value in (
            ("--case-id", arguments.case_id),
            ("--split-manifest", arguments.split_manifest),
            ("--model-bundle", arguments.model_bundle),
        ) if value in (None, "")
    ]
    if missing:
        raise ValueError("nnU-Net inference requires " + ", ".join(missing))
    bundle = load_and_validate_model_bundle(
        arguments.model_bundle,
        split_manifest_override=arguments.split_manifest,
    )
    oof_case = resolve_oof_case(bundle, arguments.case_id, arguments.fold)
    observed_input_hash = sha256_file(arguments.input.expanduser().resolve())
    if observed_input_hash != oof_case.derived_image_sha256:
        raise ValueError(
            f"Input image hash does not match the exported derived dataset for {oof_case.case_id}"
        )
    return NnUNetBackend(bundle=bundle, oof_case=oof_case)


def _run_infer(arguments: argparse.Namespace) -> int:
    try:
        backend = (
            _build_nnunet_backend(arguments)
            if arguments.backend == "nnunet"
            else TotalSegmentatorBackend(fast=arguments.fast)
        )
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


def _run_demo(arguments: argparse.Namespace) -> int:
    try:
        backend = _build_nnunet_backend(arguments)
        artifacts = run_demo(
            arguments.input,
            arguments.reference,
            arguments.output_dir,
            backend=backend,
            device=arguments.device,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("Development OOF demonstration completed successfully.")
    print(f"Evidence directory: {artifacts.output_dir}")
    print(f"Evidence ZIP: {artifacts.evidence_zip_path}")
    print(f"Dice: {artifacts.metrics['dice']:.4f}")
    print(f"HD95: {artifacts.metrics['hd95_mm_display']}")
    print(f"False-positive volume: {artifacts.metrics['false_positive_volume_ml']:.4f} mL")
    return 0


def _run_server(arguments: argparse.Namespace) -> int:
    try:
        import uvicorn
        from pansegai.web.app import create_app
    except ImportError as exc:
        print("error: install the web dependencies with: pip install -e '.[web]'", file=sys.stderr)
        print(f"details: {exc}", file=sys.stderr)
        return 1
    application = create_app(
        model_bundle=arguments.model_bundle,
        split_manifest=arguments.split_manifest,
        output_root=arguments.output_root,
    )
    uvicorn.run(application, host=arguments.host, port=arguments.port)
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

    if arguments.command == "demo":
        return _run_demo(arguments)

    if arguments.command == "serve":
        return _run_server(arguments)

    if (arguments.command == "visualize"):
        return _run_visualize(arguments)

    if (arguments.command == "review"):
        return review.run()

    parser.error(f"Unknown command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
