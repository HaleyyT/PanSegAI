"""Command-line interface for PanSegAI inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from pansegai.inference.backends import NnUNetBackend, TotalSegmentatorBackend
from pansegai.inference.demo import run_demo
from pansegai.inference.model_bundle import load_and_validate_model_bundle, resolve_oof_case, sha256_file
from pansegai.inference.runner import run_inference
from pansegai.inference.deployment_backend import DeploymentBackend


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(prog="pansegai", description="PanSegAI pancreas segmentation tooling.",)
    commands = parser.add_subparsers(dest="command", required=True)

    infer = commands.add_parser("infer", help="Segment the pancreas in a 3D CT NIfTI image.", description="Run pancreas segmentation using a selected inference backend.", formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    infer.add_argument("--input", type=Path, required=True, help="Input CT image (.nii or .nii.gz).",)
    infer.add_argument("--output", type=Path, required=True, help="Output binary mask (.nii or .nii.gz), with run JSON saved alongside it.",)
    infer.add_argument("--backend", choices=["totalsegmentator", "nnunet", "pansegai"], default="totalsegmentator", help="Segmentation backend.",)
    infer.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Execution device.",)
    infer.add_argument("--fast", action="store_true", help="Use TotalSegmentator's faster, lower-resolution model.",)
    infer.add_argument("--overwrite", action="store_true", help="Replace an existing mask and run JSON.",)
    infer.add_argument("--deployment", type=Path, help="Versioned inference_model.json for the PanSegAI backend.")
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
    serve.add_argument("--deployment", type=Path, help="Versioned inference_model.json.")
    serve.add_argument("--split-manifest", type=Path, help="Matching split manifest CSV.")
    serve.add_argument("--output-root", type=Path, default=Path("demo_outputs"), help="Directory for completed evidence packs.")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address. Keep localhost unless network access is required.")
    serve.add_argument("--port", type=int, default=8000, help="HTTP port.")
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
        if arguments.backend == "pansegai":
            if arguments.deployment is None:
                raise ValueError("PanSegAI inference requires --deployment.")
            if arguments.fast:
                raise ValueError("--fast applies only to TotalSegmentator.")
            if any((
                arguments.model_bundle, arguments.split_manifest,
                arguments.case_id, arguments.fold != "auto",
            )):
                raise ValueError(
                    "Use the deployment configuration to select the PanSegAI model; "
                    "OOF arguments belong to --backend nnunet."
                )
            backend = DeploymentBackend(arguments.deployment)
        else:
            if arguments.deployment is not None:
                raise ValueError("--deployment requires --backend pansegai.")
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
        deployment=arguments.deployment,
        model_bundle=arguments.model_bundle,
        split_manifest=arguments.split_manifest,
        output_root=arguments.output_root,
    )
    uvicorn.run(application, host=arguments.host, port=arguments.port)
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

    parser.error(f"Unknown command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
