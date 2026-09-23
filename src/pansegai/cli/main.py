"""Command-line interface for PanSegAI inference."""

from __future__ import annotations

import argparse
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Sequence

from pansegai.inference.backends import (
    NNUNetV2Backend,
    TotalSegmentatorBackend,
    choose_device,
)
from pansegai.inference.runner import run_inference
from pansegai.inference.fold2 import (
    validate_fold2_demo_reference,
    validate_fold2_demo_request,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(prog="pansegai", description="PanSegAI pancreas segmentation tooling.",)
    commands = parser.add_subparsers(dest="command", required=True)

    infer = commands.add_parser("infer", help="Segment the pancreas in a 3D CT NIfTI image.", description="Run pancreas segmentation using a selected inference backend.", formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    infer.add_argument("--input", type=Path, required=True, help="Input CT image (.nii or .nii.gz).",)
    infer.add_argument("--output", type=Path, required=True, help="Output label map (.nii or .nii.gz), with run JSON saved alongside it.",)
    infer.add_argument("--backend", choices=["totalsegmentator", "nnunetv2"], default="totalsegmentator", help="Segmentation backend.",)
    infer.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Execution device; auto selects CUDA, then nnU-Net MPS, then CPU.",
    )
    infer.add_argument("--fast", action="store_true", help="Use TotalSegmentator's faster, lower-resolution model.",)
    infer.add_argument("--overwrite", action="store_true", help="Replace an existing mask and run JSON.",)
    infer.add_argument("--model-bundle", type=Path, help="Fold-2 nnU-Net model-bundle root containing fold_2_run_contract.json.")
    infer.add_argument("--demo-case-id", help="Required for nnU-Net demo: fold-2 validation case ID, e.g. pancreas_004.")
    infer.add_argument("--protocol-manifest", type=Path, help="Required for nnU-Net demo: matching frozen target protocol manifest.csv.")
    infer.add_argument("--reference", type=Path, help="Optional raw reference label; enables mapped reference overlays and per-class Dice.")
    infer.add_argument("--overlay-dir", type=Path, help="Optional new directory for a static multi-slice HTML report.")
    infer.add_argument("--preprocessing-workers", type=int, default=1, help="nnU-Net preprocessing workers; one is safest for a local one-case demo.")
    infer.add_argument("--export-workers", type=int, default=1, help="nnU-Net export workers; one is safest for a local one-case demo.")
    infer.add_argument("--disable-tta", action="store_true", help="Disable mirrored test-time augmentation for a faster local demo; do not compare its metric with full-TTA fold results.")
    serve = commands.add_parser("serve-fold2", help="Serve a local browser upload demo for one guarded fold-2 model.")
    serve.add_argument("--model-bundle", type=Path, required=True)
    serve.add_argument("--protocol-manifest", type=Path, required=True)
    serve.add_argument("--output-root", type=Path, default=Path("demo_outputs"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Inference device; auto selects CUDA, then MPS, then CPU.",
    )
    serve.add_argument("--preprocessing-workers", type=int, default=1)
    serve.add_argument("--export-workers", type=int, default=1)
    serve.add_argument("--disable-tta", action="store_true")
    from pansegai.cli.demo import add_commands
    add_commands(commands)
    return parser


def _validate_fold2_demo_input(arguments: argparse.Namespace) -> tuple[dict[str, object], dict[str, str]]:
    """Bind a live demonstration scan to its target, protocol and held-out fold."""
    if arguments.model_bundle is None or arguments.demo_case_id is None or arguments.protocol_manifest is None:
        raise ValueError("nnU-Net demo requires --model-bundle, --demo-case-id and --protocol-manifest.")
    verified = validate_fold2_demo_request(
        input_path=arguments.input,
        model_root=arguments.model_bundle,
        protocol_manifest=arguments.protocol_manifest,
        case_id=arguments.demo_case_id,
    )
    return verified.contract, verified.manifest_row


def _run_infer(arguments: argparse.Namespace) -> int:
    backend: TotalSegmentatorBackend | NNUNetV2Backend

    try:
        contract: dict[str, object] | None = None
        if arguments.backend == "nnunetv2":
            contract, manifest_row = _validate_fold2_demo_input(arguments)
            if arguments.reference is not None:
                validate_fold2_demo_reference(arguments.reference, manifest_row)
            backend = NNUNetV2Backend(
                arguments.model_bundle,
                demo_case_id=arguments.demo_case_id,
                preprocessing_workers=arguments.preprocessing_workers,
                export_workers=arguments.export_workers,
                disable_tta=arguments.disable_tta,
            )
            device = choose_device(arguments.device, allow_mps=True)
        else:
            backend = TotalSegmentatorBackend(fast=arguments.fast)
            device = choose_device(arguments.device, allow_mps=False)
        print(f"Resolved inference device: {device}")
        artifacts = run_inference(arguments.input, arguments.output, backend=backend, device=device, overwrite=arguments.overwrite,)
        if arguments.overlay_dir is not None:
            # Matplotlib is optional at inference startup. Import it only when
            # the user actually asks for a visual evidence report.
            from pansegai.inference.demo import map_reference_labels, per_class_dice, render_demo_views
            label_names = ({1: "pancreas + tumour union"} if contract and len(set(dict(contract["target_mapping"]).values())) == 2 else {1: "pancreas", 2: "tumour"})
            with TemporaryDirectory(prefix="pansegai-demo-reference-") as temporary:
                mapped_reference = None
                if arguments.reference is not None:
                    mapped_reference = map_reference_labels(reference_path=arguments.reference, image_path=arguments.input, target_mapping=dict(contract["target_mapping"]) if contract else {"0": 0, "1": 1}, output_path=Path(temporary) / "reference.nii.gz")
                report = render_demo_views(image_path=arguments.input, prediction_path=artifacts.mask_path, reference_path=mapped_reference, output_dir=arguments.overlay_dir, title=f"PanSegAI | {arguments.backend} | {arguments.demo_case_id or arguments.input.stem}", target_name=str(contract.get("target_mapping_version")) if contract else "TotalSegmentator pancreas", label_names=label_names, run_metadata_path=artifacts.metadata_path)
                if mapped_reference is not None:
                    metrics = per_class_dice(artifacts.mask_path, mapped_reference, backend_result_labels(backend))
                    (report.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("Inference completed successfully.")
    print(f"Mask: {artifacts.mask_path}")
    print(f"Metadata: {artifacts.metadata_path}")
    if arguments.overlay_dir is not None:
        print(f"Multi-slice viewer: {arguments.overlay_dir.expanduser().resolve() / 'index.html'}")
        metric_path = arguments.overlay_dir.expanduser().resolve() / "metrics.json"
        if metric_path.is_file():
            print(f"Metrics: {metric_path}")
    return 0


def backend_result_labels(backend: TotalSegmentatorBackend | NNUNetV2Backend) -> frozenset[int]:
    """Read declared model output labels without inferring them from predictions."""
    if isinstance(backend, NNUNetV2Backend):
        contract, _, _ = backend._load_contract()
        return frozenset(int(value) for value in dict(contract["target_mapping"]).values())
    return frozenset({0, 1})


def _run_server(arguments: argparse.Namespace) -> int:
    try:
        import uvicorn
        from pansegai.web.app import create_fold2_app
    except ImportError as exc:
        print("error: install web dependencies with: python -m pip install -e '.[web]'", file=sys.stderr)
        print(f"details: {exc}", file=sys.stderr)
        return 1
    application = create_fold2_app(
        model_root=arguments.model_bundle,
        protocol_manifest=arguments.protocol_manifest,
        output_root=arguments.output_root,
        device=choose_device(arguments.device, allow_mps=True),
        preprocessing_workers=arguments.preprocessing_workers,
        export_workers=arguments.export_workers,
        disable_tta=arguments.disable_tta,
    )
    uvicorn.run(application, host=arguments.host, port=arguments.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the PanSegAI command-line interface."""
    parser = build_parser()
    arguments = parser.parse_args(argv)

    if arguments.command in {"configure", "doctor", "demo", "studio", "inspect"}:
        from pansegai.cli.demo import dispatch
        return dispatch(arguments)

    if (arguments.command == "infer"):
        return _run_infer(arguments)

    if arguments.command == "serve-fold2":
        return _run_server(arguments)

    parser.error(f"Unknown command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
