"""Command-line interface for PanSegAI inference."""

from __future__ import annotations

import argparse
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Sequence

from pansegai.cli import review
from pansegai.inference.backends import (
    NNUNetV2Backend,
    TotalSegmentatorBackend,
    choose_device,
)
from pansegai.inference.runner import run_inference
from pansegai.inference.registry import total_adapter_ready, get_model, model_catalog
from pansegai.inference.mri import MRIReviewBackend, validate_mri_review_request
from pansegai.inference.mri_release import MRIReleaseBackend, load_release_policy, classify_mri_upload
from pansegai.inference.cancellation import RunCancellation
from pansegai.inference.fold2 import (
    validate_fold2_demo_reference,
    validate_fold2_demo_request,
)
from pansegai.visualization import slices


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(prog="pansegai", description="PanSegAI pancreas segmentation tooling.",)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser('client-studio', help='Colourful guided CPU inference with the sealed CT/MRI client routes; pass --config handover/routes.json.')
    infer = commands.add_parser("infer", help="Segment the pancreas in CT or verified MRI T2 development NIfTI.", description="Run pancreas segmentation using a selected inference backend.", formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    infer.add_argument("--input", type=Path, required=True, help="Input 3D CT or verified MRI T2 review image (.nii or .nii.gz).",)
    destination=infer.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="Output label map (.nii or .nii.gz), with run JSON saved alongside it.")
    destination.add_argument("--out", dest="output_dir", type=Path, help="Create a mask, metadata and a single-file offline slice/3D review report.")
    infer.add_argument("--backend", choices=["totalsegmentator", "nnunetv2"], help="Legacy backend option; defaults to TotalSegmentator when --model is omitted.",)
    infer.add_argument("--model", choices=["pansegai", "nnunet", "totalsegmentator"], help="Registered model; pending models are refused, with no fallback.")
    infer.add_argument("--modality", choices=["auto", "CT", "MRI_T2"], help="Configured routes use image-bound metadata; an explicit declaration overrides uncertainty. Unconfigured legacy commands default to CT.")
    infer.add_argument("--config", type=Path, help="CT/MRI routes JSON, also selectable through PANSEGAI_ROUTES_CONFIG. Configured runs default to the bound nnU-Net model.")
    infer.add_argument("--input-metadata", type=Path, help="Image-bound modality declaration; auto mode looks for the adjacent scan.json.")
    models = commands.add_parser("models", help="Show registered models, modality, device support and deployment readiness.")
    models.add_argument("--modality", choices=["CT", "MRI_T2"], default="CT")
    models.add_argument("--model-bundle", type=Path, help="Optional guarded CT fold-2 bundle to verify.")
    models.add_argument("--mri-release-policy", type=Path, help="Verify MRI research deployment readiness.")
    models.add_argument("--json", action="store_true", help="Print machine-readable registry records.")
    infer.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Execution device; auto selects CUDA, then nnU-Net MPS, then CPU.",
    )
    infer.add_argument("--fast", action="store_true", help="Use TotalSegmentator's faster, lower-resolution model.",)
    infer.add_argument("--overwrite", action="store_true", help="Replace an existing mask and run JSON.",)
    infer.add_argument("--model-bundle", type=Path, help="Fold-2 nnU-Net model-bundle root containing fold_2_run_contract.json.")
    infer.add_argument("--mri-release-policy", type=Path, help="Recorded MRI T2 research-release policy; enables general T2 uploads.")
    infer.add_argument("--inference-strategy", choices=["single", "ensemble"], default="single", help="MRI research release: one fold or probability mean of folds 0/1/2.")
    infer.add_argument("--mri-review", action="store_true", help="Opt into verified MRI T2 development review; general MRI deployment remains pending.")
    infer.add_argument("--demo-case-id", "--review-case-id", help="Required verified development case ID, e.g. pancreas_004 for CT or MCF_0122 for MRI review.")
    infer.add_argument("--protocol-manifest", type=Path, help="Required for nnU-Net demo: matching frozen target protocol manifest.csv.")
    infer.add_argument("--reference", type=Path, help="Optional raw reference label; enables mapped reference overlays and per-class Dice.")
    infer.add_argument("--overlay-dir", type=Path, help="New directory for an offline slice-navigation and 3D HTML report; automatic with --out.")
    infer.add_argument("--preprocessing-workers", type=int, default=1, help="nnU-Net preprocessing workers; one is safest for a local one-case demo.")
    infer.add_argument("--export-workers", type=int, default=1, help="nnU-Net export workers; one is safest for a local one-case demo.")
    infer.add_argument("--enable-tta", action="store_true", help="MRI research release only: enable full mirrored predictions; slower, runtime not profiled for ensemble.")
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
    mri_server = commands.add_parser('serve-mri-review', aliases=['serve-mri'], help='Serve verified MRI T2 development cases using one recorded held-out fold; not a release model.')
    mri_server.add_argument('--mri-release-policy', type=Path)
    mri_server.add_argument('--model-bundle', type=Path, required=True)
    mri_server.add_argument('--protocol-manifest', type=Path, required=True)
    mri_server.add_argument('--output-root', type=Path, default=Path('mri_review_outputs'))
    mri_server.add_argument('--host', default='127.0.0.1')
    mri_server.add_argument('--port', type=int, default=8025)
    mri_server.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    mri_server.add_argument('--preprocessing-workers', type=int, default=1)
    mri_server.add_argument('--export-workers', type=int, default=1)
    mri_server.add_argument('--enable-tta', action='store_true')
    mri_server.add_argument('--disable-tta', action='store_true')
    routed=commands.add_parser('serve',help='Serve one UI with configured CT and MRI model routes.')
    routed.add_argument('--config',type=Path,required=True)
    routed.add_argument('--output-root',type=Path,default=Path('demo_outputs'))
    routed.add_argument('--host',default='127.0.0.1')
    routed.add_argument('--port',type=int,default=8020)
    verify=commands.add_parser('verify-run',help='Verify saved output identity/geometry, runtime budget and optional CPU/CUDA consistency.')
    verify.add_argument('--metadata',type=Path,required=True)
    verify.add_argument('--input',type=Path,help='Original scan when the recorded upload path has expired; its SHA-256 must match.')
    verify.add_argument('--prediction',type=Path,help='Downloaded or relocated mask; its recorded SHA-256 must match.')
    verify.add_argument('--comparison-run',type=Path,help='Metadata from the same model/input/settings on the other CPU/CUDA device.')
    verify.add_argument('--comparison-input',type=Path,help='Hash-matching original scan for the comparison run.')
    verify.add_argument('--comparison-prediction',type=Path,help='Hash-matching relocated comparison mask.')
    verify.add_argument('--max-runtime-seconds',type=float)
    verify.add_argument('--minimum-mask-dice',type=float,default=0.999)
    verify.add_argument('--output',type=Path,required=True,help='New JSON verification report; existing files are not replaced.')
    surface = commands.add_parser('render3d', help='Render an existing prediction mask without new inference.')
    surface.add_argument('--mask',type=Path,required=True)
    surface.add_argument('--out',type=Path,required=True)
    surface.add_argument('--title',default='PanSegAI predicted surface')
    report = commands.add_parser('report', help='Combine a saved scan and mask into one offline HTML slice/3D report; no inference.')
    report.add_argument('--image', type=Path, required=True)
    report.add_argument('--mask', type=Path, required=True)
    report.add_argument('--reference', type=Path)
    report.add_argument('--metadata', type=Path, help='Matching run JSON; verifies scan/mask identities and supplies modality.')
    report.add_argument('--modality', choices=['CT', 'MRI_T2'], help='Required when matching run metadata is not supplied.')
    report.add_argument('--output', type=Path, required=True, help='New standalone .html file.')
    report.add_argument('--title', default='PanSegAI scan review')
    score = commands.add_parser('evaluate-case',help='Score a saved native-grid mask without new inference.')
    score.add_argument('--prediction',type=Path,required=True)
    score.add_argument('--reference',type=Path,required=True)
    score.add_argument('--target',choices=['ct_union','ct_pancreas','mri_pancreas'],required=True)
    score.add_argument('--output',type=Path,required=True)
    from pansegai.cli.demo import add_commands
    add_commands(commands)

    visualize =commands.add_parser("visualize", help="Save one slice of a scan, a mask, or both together.", description="Render a scan-only, mask-only or scan+mask overlay PNG for a single slice. Pass --interactive to keep choosing slices from the terminal.", formatter_class=argparse.ArgumentDefaultsHelpFormatter,)
    visualize.add_argument("--image", type=Path, required=True, help="CT/MRI scan (.nii or .nii.gz).",)
    visualize.add_argument("--mask", type=Path, help="Binary 0/1 mask on the same grid as --image (.nii or .nii.gz), e.g. from 'pansegai infer'.",)
    visualize.add_argument("--axis", choices=list(slices.AXES), default="axial", help="Plane to slice through.",)
    visualize.add_argument("--slice", type=int, help="Slice index. Defaults to the middle slice.",)
    visualize.add_argument("--mode", choices=list(slices.MODES), help="What to render. Defaults to 'overlay' if --mask is given, else 'scan'.",)
    visualize.add_argument("--output", type=Path, required=True, help="PNG path to save.",)
    visualize.add_argument("--interactive", action="store_true", help="Keep prompting for a new slice, plane or mode until you quit.",)

    surface = commands.add_parser('visualize-3d', help='Export a binary mask as a standalone offline 3D HTML view.')
    surface.add_argument('--mask', type=Path, required=True, help='Predicted binary NIfTI mask; no inference is run.')
    surface.add_argument('--output', type=Path, required=True, help='New self-contained .html file; existing files are refused.')

    commands.add_parser("review", help="Step-by-step guided walkthrough (uses the bundled sample result).", description="Interactive walkthrough: choose a scan, choose a plane and slice, save the generated mask (.nii.gz) to a folder, then optionally save mask-only or scan+mask overlay pictures there. Live segmentation isn't connected yet, so the mask and pictures come from the bundled sample files.",)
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
        from pansegai.inference.cli_routing import configure_inference
        configure_inference(arguments)
        if getattr(arguments,'output_dir',None) is not None:
            folder=arguments.output_dir.expanduser().resolve()
            if folder==arguments.input.expanduser().resolve(): raise ValueError('--out cannot be the input image.')
            if folder.exists() and not folder.is_dir(): raise ValueError('--out must be a directory.')
            if not arguments.input.expanduser().is_file(): raise ValueError(f'Input image does not exist: {arguments.input}')
            name=arguments.input.name
            if not name.lower().endswith(('.nii','.nii.gz')): raise ValueError('Input must be a .nii or .nii.gz file.')
            stem=name[:-7] if name.lower().endswith('.nii.gz') else name[:-4]
            folder.mkdir(parents=True,exist_ok=True)
            arguments.output=folder/(stem+'_pancreas.nii.gz')
            if arguments.overlay_dir is None:
                arguments.overlay_dir=folder/(stem+'_report')
        if arguments.overlay_dir is not None and arguments.overlay_dir.expanduser().exists():
            raise ValueError('Review report directory already exists; choose a new directory.')
        from pansegai.inference.frozen import is_frozen_bundle, run_frozen_cli
        if is_frozen_bundle(arguments.model_bundle):
            return run_frozen_cli(arguments)
        from pansegai.inference.pretrained import is_pretrained_bundle, run_pretrained_cli
        if is_pretrained_bundle(arguments.model_bundle):
            return run_pretrained_cli(arguments)
        model_id = arguments.model or ("nnunet" if arguments.backend == "nnunetv2" else "totalsegmentator")
        selected_model = get_model(model_id, arguments.modality)
        if arguments.backend and selected_model.backend != arguments.backend:
            raise ValueError("--model and --backend select different models; choose one consistent selection.")
        mri_release = arguments.mri_release_policy is not None
        if arguments.enable_tta and (not mri_release or model_id!='nnunet' or arguments.disable_tta):
            raise ValueError('--enable-tta requires MRI nnU-Net release and cannot be combined with --disable-tta.')
        if mri_release and model_id=='nnunet': arguments.disable_tta=not arguments.enable_tta
        if mri_release and (arguments.modality != 'MRI_T2' or arguments.mri_review or model_id == 'pansegai'):
            raise ValueError('MRI release policy requires MRI_T2 baseline/comparator and cannot be mixed with --mri-review.')
        if arguments.inference_strategy != 'single' and (not mri_release or model_id != 'nnunet'):
            raise ValueError('Ensemble strategy requires the MRI nnU-Net research release.')
        mri_review = arguments.mri_review and arguments.modality == 'MRI_T2' and model_id in {'nnunet', 'totalsegmentator'}
        if arguments.mri_review and not mri_review:
            raise ValueError('--mri-review requires --model nnunet or totalsegmentator with --modality MRI_T2.')
        if model_id == "pansegai" or (arguments.modality != "CT" and not (mri_review or mri_release)):
            raise ValueError(next(r["reason"] for r in model_catalog(modality=arguments.modality, interface="cli") if r["id"] == model_id))
        arguments.backend = selected_model.backend
        if model_id == "nnunet" and arguments.fast:
            raise ValueError("--fast applies to TotalSegmentator only; use --disable-tta for nnU-Net.")
        if model_id == "totalsegmentator" and arguments.disable_tta:
            raise ValueError("--disable-tta applies to nnU-Net only; TotalSegmentator uses its recorded upstream settings.")
        if arguments.reference is not None and arguments.overlay_dir is None:
            raise ValueError("--reference requires --overlay-dir to generate comparison metrics and a review report.")
        if arguments.device != "auto" and arguments.device not in selected_model.devices:
            raise ValueError(f"{selected_model.name} does not support {arguments.device}.")
        contract: dict[str, object] | None = None
        if mri_release:
            if arguments.model_bundle is None:
                raise ValueError('MRI release requires --model-bundle pointing to verified fold_0.')
            probe=MRIReleaseBackend(arguments.model_bundle, policy_path=arguments.mri_release_policy, strategy=arguments.inference_strategy)
            contract,_,_=probe._load_contract()
            release_context=classify_mri_upload(arguments.input,case_id=arguments.demo_case_id or arguments.input.name.removesuffix('.gz').removesuffix('.nii'),protocol_manifest=arguments.protocol_manifest or Path(contract['protocol_manifest_path']),contract=contract,strategy=arguments.inference_strategy,policy_path=arguments.mri_release_policy)
            if arguments.fast: raise ValueError('MRI comparator uses standard total_mr; --fast is unsupported.')
        if mri_review:
            if arguments.model_bundle is None or arguments.demo_case_id is None or arguments.protocol_manifest is None:
                raise ValueError('MRI review requires --model-bundle, --review-case-id and --protocol-manifest.')
            verified = validate_mri_review_request(input_path=arguments.input, model_root=arguments.model_bundle, protocol_manifest=arguments.protocol_manifest, case_id=arguments.demo_case_id)
            contract, manifest_row = verified.contract, verified.manifest_row
            if arguments.reference is not None:
                validate_fold2_demo_reference(arguments.reference, manifest_row)
        if arguments.backend == "nnunetv2":
            if not (mri_review or mri_release):
                if getattr(arguments, '_routed_run', False):
                    from pansegai.inference.uploads import classify_upload
                    contract, _, _ = NNUNetV2Backend(arguments.model_bundle)._load_contract()
                    release_context = classify_upload(arguments.input,
                        case_id=arguments.demo_case_id or arguments.input.name.removesuffix('.gz').removesuffix('.nii'),
                        original_filename=arguments.input.name,
                        protocol_manifest=arguments.protocol_manifest, contract=contract)
                else:
                    contract, manifest_row = _validate_fold2_demo_input(arguments)
                    if arguments.reference is not None:
                        validate_fold2_demo_reference(arguments.reference, manifest_row)
            backend_class = MRIReleaseBackend if mri_release else MRIReviewBackend if mri_review else NNUNetV2Backend
            backend = backend_class(
                arguments.model_bundle,
                demo_case_id=None if getattr(arguments, '_routed_run', False) else arguments.demo_case_id,
                preprocessing_workers=arguments.preprocessing_workers,
                export_workers=arguments.export_workers,
                disable_tta=arguments.disable_tta,
                **({'cancellation': RunCancellation()} if mri_review or mri_release else {}),
                **({'policy_path': arguments.mri_release_policy, 'strategy': arguments.inference_strategy} if mri_release else {}),
            )
            device = choose_device(arguments.device, allow_mps=not (mri_review or mri_release))
        else:
            backend = TotalSegmentatorBackend(fast=arguments.fast, **({'task': 'total_mr', 'cancellation': RunCancellation()} if mri_review or mri_release else {}))
            device = choose_device(arguments.device, allow_mps=False)
        print(f"Resolved inference device: {device}", flush=True)
        declaration=getattr(arguments, '_modality_declaration', None) or {}
        print(f"Modality: {arguments.modality} · source: {declaration.get('source', 'explicit/legacy selection')}", flush=True)
        artifacts = run_inference(arguments.input, arguments.output, backend=backend, device=device, overwrite=arguments.overwrite, **({'modality': 'MRI_T2'} if mri_review or mri_release else {}), **({'expected_input_sha256': declaration['input_sha256']} if declaration.get('input_sha256') else {}))
        if artifacts.metadata_path.is_file():
            metadata = json.loads(artifacts.metadata_path.read_text())
            if mri_review:
                metadata['development_review_only'] = True
                if model_id == 'totalsegmentator':
                    metadata['training_exposure'] = 'UNKNOWN_PRETRAINING_EXPOSURE'
            metadata["requested_device"] = arguments.device
            metadata["resolved_device"] = device
            if getattr(arguments, '_modality_declaration', None):
                metadata['modality_declaration'] = arguments._modality_declaration
            if getattr(arguments, '_routed_run', False):
                metadata['routing'] = arguments._routing_identity
                if model_id == 'nnunet' and arguments.modality == 'CT':
                    metadata['upload_context'] = release_context
            if artifacts.mask_path.is_file():
                from pansegai.inference.demo import prediction_metrics
                metadata['prediction_measurements'] = prediction_metrics(artifacts.mask_path)
                metadata['comparison_status'] = 'REFERENCE_REPORT_REQUESTED' if arguments.reference else 'NOT_EVALUATED_NO_REFERENCE'
            if mri_release:
                metadata['development_review_only']=False
                metadata['upload_context']=release_context
                metadata['training_exposure']=release_context['training_exposure'] if model_id=='nnunet' else 'UNKNOWN_PRETRAINING_EXPOSURE'
                metadata['inference_strategy']=arguments.inference_strategy if model_id=='nnunet' else None
            metadata["model_selection"] = {"id": selected_model.id, "name": selected_model.name,
                                           "modality": arguments.modality, "stage": selected_model.stage,
                                           "fold": (contract or {}).get("fold") if model_id == 'nnunet' else None,
                                           "checkpoint_sha256": (contract or {}).get("checkpoint_final_sha256") if model_id == 'nnunet' else None}
            if mri_release and arguments.inference_strategy=='ensemble':
                metadata['model_selection'].update(fold=None, checkpoint_sha256=None, folds=[0,1,2])
            artifacts.metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        if arguments.overlay_dir is not None:
            # Matplotlib is optional at inference startup. Import it only when
            # the user actually asks for a visual evidence report.
            from pansegai.inference.demo import map_reference_labels, per_class_dice, render_demo_views, live_binary_metrics
            label_names = ({1: "pancreas"} if contract is None or len(set(dict(contract["target_mapping"]).values())) == 2 else {1: "pancreas", 2: "tumour"})
            with TemporaryDirectory(prefix="pansegai-demo-reference-") as temporary:
                mapped_reference = None
                if arguments.reference is not None:
                    mapped_reference = map_reference_labels(reference_path=arguments.reference, image_path=arguments.input, target_mapping=dict(contract["target_mapping"]) if contract else {"0": 0, "1": 1, "2": 1}, output_path=Path(temporary) / "reference.nii.gz")
                report = render_demo_views(image_path=arguments.input, prediction_path=artifacts.mask_path, reference_path=mapped_reference, output_dir=arguments.overlay_dir, title=f"PanSegAI | {arguments.backend} | {arguments.demo_case_id or arguments.input.stem}", target_name=str(contract.get("target_mapping_version")) if contract else "TotalSegmentator pancreas", label_names=label_names, run_metadata_path=artifacts.metadata_path, offline_navigation=True)
                if mapped_reference is not None:
                    metrics = {**live_binary_metrics(artifacts.mask_path,mapped_reference), **per_class_dice(artifacts.mask_path, mapped_reference, backend_result_labels(backend))}
                    (report.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
                    completed=json.loads(artifacts.metadata_path.read_text())
                    completed['comparison_status']='EVALUATED'
                    completed['comparison_metrics']=metrics
                    completed['comparison_report']=str(report.output_dir/'metrics.json')
                    artifacts.metadata_path.write_text(json.dumps(completed,indent=2)+'\n')

    except KeyboardInterrupt:
        print('Inference cancelled; model workers were stopped.', file=sys.stderr)
        return 130

    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if artifacts.metadata_path.is_file():
        completed=json.loads(artifacts.metadata_path.read_text())
        print(f"Modality: {arguments.modality}")
        runtime=completed.get('runtime_seconds', {})
        if isinstance(runtime, dict) and runtime.get('total_until_metadata') is not None:
            print(f"Runtime through mask/metadata: {runtime['total_until_metadata']:.3f} seconds")
        checkpoint=completed.get('model_selection', {}).get('checkpoint_sha256')
        if checkpoint:
            print(f'Checkpoint SHA-256: {checkpoint}')
        elif completed.get('backend', {}).get('members'):
            for member in completed['backend']['members']:
                print(f"Checkpoint fold {member['fold']} SHA-256: {member['checkpoint_sha256']}")
        measurements=completed.get('prediction_measurements',{})
        if measurements:
            print(f"Predicted pancreas volume: {measurements['prediction_volume_ml']:.2f} mL")
            print(f"Foreground voxels: {measurements['predicted_foreground_voxels']} · components: {measurements['predicted_component_count']}")
        if arguments.reference is None:print('Comparison metrics: Not evaluated (no reference supplied).')
        elif arguments.overlay_dir is not None:
            metric_file=arguments.overlay_dir/'metrics.json'
            if metric_file.is_file():
                values=json.loads(metric_file.read_text())
                print('Comparison metrics: '+json.dumps({key:values.get(key) for key in ['dice','iou','precision','recall','hd95_mm']},allow_nan=False))
    print("Inference completed successfully.")
    print(f"Mask: {artifacts.mask_path}")
    print(f"Metadata: {artifacts.metadata_path}")
    if arguments.overlay_dir is not None:
        from pansegai.cli.report_links import print_review_links
        print_review_links(arguments.overlay_dir)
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
        device=choose_device(arguments.device, allow_mps=arguments.command not in {'serve-mri-review','serve-mri'}),
        preprocessing_workers=arguments.preprocessing_workers,
        export_workers=arguments.export_workers,
        disable_tta=arguments.disable_tta or (getattr(arguments,'mri_release_policy',None) is not None and not getattr(arguments,'enable_tta',False)),
        mri_review=arguments.command in {'serve-mri-review','serve-mri'},
        mri_release_policy=getattr(arguments,'mri_release_policy',None),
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
    tokens=list(sys.argv[1:] if argv is None else argv)
    if tokens and tokens[0] == 'client-studio':
        from pansegai.cli.client import main as client_main
        return client_main(['--interactive', *tokens[1:]])
    parser = build_parser()
    known={'infer','models','serve','verify-run','visualize-3d','render3d','report','evaluate-case','serve-fold2','serve-mri-review','serve-mri','configure','doctor','demo','studio','inspect','review','visualize'}
    if tokens and not tokens[0].startswith('-') and tokens[0] not in known:
        if tokens[0].lower().endswith(('.nii','.nii.gz')) or Path(tokens[0]).exists():
            tokens=['infer','--input',tokens[0],*tokens[1:]]
    arguments = parser.parse_args(tokens)
    arguments._provided_options = {token.split('=', 1)[0] for token in tokens if token.startswith('--')}
    if arguments.command == 'report':
        try:
            from pansegai.visualization.offline_report import export_offline_report
            result = export_offline_report(arguments.image, arguments.mask, arguments.output,
                reference_path=arguments.reference, metadata_path=arguments.metadata,
                modality=arguments.modality, title=arguments.title)
            print(f'Offline slice and 3D report: {result}')
            print('Open this HTML file in a browser; no server or network is required.')
            return 0
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'Could not create offline report: {exc}', file=sys.stderr)
            return 2
    if arguments.command in {'render3d','evaluate-case'}:
        try:
            if arguments.command=='render3d':
                from pansegai.visualization.surface import render_surface
                report=render_surface(arguments.mask,arguments.out,title=arguments.title)
                print(json.dumps(report,indent=2))
                print('3D viewer:',arguments.out.resolve()/'index.html')
            else:
                from pansegai.inference.demo import map_reference_labels,live_binary_metrics
                from pansegai.evaluation.acceptance import digest
                if arguments.output.exists():raise ValueError('Evaluation output already exists; choose a new path.')
                import nibabel as nib
                import numpy as np
                prediction = nib.load(arguments.prediction)
                values = np.asanyarray(prediction.dataobj)
                if prediction.ndim != 3 or values.dtype.kind not in 'biuf' or not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
                    raise ValueError('Saved prediction must be a finite 3D binary mask with labels 0/1.')
                mapping={'0':0,'1':1,**({'2':1 if arguments.target=='ct_union' else 0} if arguments.target.startswith('ct_') else {})}
                with TemporaryDirectory(prefix='pansegai-score-') as temporary:
                    reference=map_reference_labels(reference_path=arguments.reference,image_path=arguments.prediction,target_mapping=mapping,output_path=Path(temporary)/'mapped.nii.gz')
                    report=live_binary_metrics(arguments.prediction,reference)
                report.update(target=arguments.target,prediction_sha256=digest(arguments.prediction),reference_sha256=digest(arguments.reference),scope='Saved-mask scoring in original image space; no new inference')
                arguments.output.parent.mkdir(parents=True,exist_ok=True)
                arguments.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
            return 0
        except (ValueError,OSError,KeyError,TypeError,ImportError) as exc:
            print(f'error: {exc}',file=sys.stderr);return 2
    if arguments.command=='serve':
        try:
            import uvicorn
            from pansegai.web.routing import create_routed_app
            app=create_routed_app(arguments.config,output_root=arguments.output_root)
            uvicorn.run(app,host=arguments.host,port=arguments.port)
            return 0
        except (OSError,ValueError,KeyError,TypeError,ImportError) as exc:
            print(f'error: {exc}',file=sys.stderr);return 2
    if arguments.command=='verify-run':
        from pansegai.evaluation.acceptance import verify_saved_run
        try:
            report=verify_saved_run(arguments.metadata,comparison_metadata=arguments.comparison_run,max_runtime_seconds=arguments.max_runtime_seconds,minimum_mask_dice=arguments.minimum_mask_dice,
                                    input_path=arguments.input,prediction_path=arguments.prediction,
                                    comparison_input_path=arguments.comparison_input,comparison_prediction_path=arguments.comparison_prediction)
            if arguments.output.exists(): raise ValueError('Verification report already exists; choose a new output.')
            arguments.output.parent.mkdir(parents=True,exist_ok=True)
            arguments.output.write_text(json.dumps(report,indent=2)+'\n')
            print(f"{report['status']}: {arguments.output}")
            return 0 if report['status']=='PASS' else 1
        except (ValueError,OSError,KeyError,TypeError) as exc:
            print(f'error: {exc}',file=sys.stderr);return 2

    if arguments.command == "models":
        contract, error = {}, None
        if arguments.model_bundle is not None:
            try:
                from pansegai.inference.frozen import is_frozen_bundle, load_binding
                if is_frozen_bundle(arguments.model_bundle):
                    contract, _, _ = load_binding(arguments.model_bundle, check_runtime=True)
                else:
                    contract, _, _ = (MRIReleaseBackend(arguments.model_bundle,policy_path=arguments.mri_release_policy) if arguments.modality=='MRI_T2' and arguments.mri_release_policy else NNUNetV2Backend(arguments.model_bundle))._load_contract()
            except (OSError, ValueError, RuntimeError) as exc:
                error = str(exc)
        catalog = model_catalog(modality=arguments.modality, interface="cli",
                                nnunet_ready=bool(contract), nnunet_error=error, contract=contract)
        from pansegai.inference.frozen import is_frozen_bundle, frozen_catalog
        if is_frozen_bundle(arguments.model_bundle):
            from pansegai.inference.client_models import comparator_catalog
            catalog = frozen_catalog(contract, modality=arguments.modality, error=error) + [comparator_catalog(arguments.model_bundle, arguments.modality)]
        if arguments.modality=='MRI_T2' and arguments.mri_release_policy:
            for record in catalog:
                record['available']=bool(contract) and (record['id']=='nnunet' or record['id']=='totalsegmentator' and total_adapter_ready())
                record['devices']=('cpu','cuda')
                record['reason']=error or ('Verified MRI T2 research release; general upload exposure unverified.' if record['available'] else 'Candidate not promoted or adapter not installed.')
                if record['id']=='nnunet' and record['available']:
                    record['strategies']=['single','ensemble']
                    record['binding']={key:contract.get(key) for key in
                                       ('fold','trainer','planned_training_epochs',
                                        'checkpoint_final_sha256','target_mapping_version')}
        if arguments.json:
            print(json.dumps({"schema_version": 1, "modality": arguments.modality, "models": catalog}, indent=2))
        else:
            from rich.console import Console
            from rich.table import Table
            table = Table(title=f"PanSegAI model registry · {arguments.modality}")
            for column in ("Model", "Devices", "Status", "Details"):
                table.add_column(column)
            for record in catalog:
                binding=record.get('binding')
                details=record['reason']
                if binding:
                    details+=(f"\nFold: {binding['fold']}; epochs: {binding['planned_training_epochs']}"
                              f"\nTrainer: {binding['trainer']}"
                              f"\nCheckpoint SHA256: {binding['checkpoint_final_sha256']}")
                table.add_row(record['name'], ', '.join(record['devices']),
                              '[green]Ready[/green]' if record['available'] else '[yellow]Pending[/yellow]', details)
            Console().print(table)
        return 0

    if arguments.command in {"configure", "doctor", "demo", "studio", "inspect"}:
        from pansegai.cli.demo import dispatch
        return dispatch(arguments)

    if (arguments.command == "infer"):
        return _run_infer(arguments)

    if arguments.command in {"serve-fold2", "serve-mri-review", "serve-mri"}:
        return _run_server(arguments)

    if (arguments.command == "visualize"):
        return _run_visualize(arguments)

    if arguments.command == 'visualize-3d':
        from pansegai.visualization.surface import export_surface_html
        try:
            result = export_surface_html(arguments.mask, arguments.output)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'Could not create 3D view: {exc}', file=sys.stderr)
            return 2
        print(f'Saved offline 3D prediction view to {result}')
        return 0

    if (arguments.command == "review"):
        return review.run()

    parser.error(f"Unknown command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
