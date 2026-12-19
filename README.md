# PanSegAI

PanSegAI is a University of Sydney capstone team project for segmenting the pancreas in 3D abdominal CT and T2-weighted MRI. It brings model inference, native-grid evaluation and visual review into one Python application. The portfolio build includes a synthetic scan and mask so you can try the review workflow without patient data, a GPU or a model download.

## Try the synthetic review

From the repository root, use Python 3.11 or newer in a virtual environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[dev]"

pansegai report --image prototype/assets/ct_scan.nii.gz \
  --mask prototype/assets/pancreas_mask.nii.gz \
  --modality CT --output pansegai-synthetic-review.html
```

Open the HTML file in your browser to inspect the slices and 3D mask. The bundled mask comes from a geometric generator. Both files can be regenerated with `python scripts/make_synthetic_demo.py`. To verify the evaluation path without downloading a model, score the fixture mask against itself.

```sh
pansegai evaluate-case --prediction prototype/assets/pancreas_mask.nii.gz \
  --reference prototype/assets/pancreas_mask.nii.gz \
  --target ct_pancreas --output pansegai-synthetic-metrics.json

python -m pytest -q tests/smoke/test_package_import.py \
  tests/unit/test_cli_review.py tests/unit/test_metrics.py tests/unit/test_geometry.py \
  tests/unit/test_visualization_slices.py tests/unit/test_visualization_surface.py \
  tests/unit/test_offline_report.py
```

Self-comparison should give Dice 1.0. It verifies the evaluation pipeline with known inputs.

## Architecture

| Component | Implementation |
| --- | --- |
| Input and preprocessing | NiBabel reads NIfTI volumes. Geometry checks validate shape, affine and spacing before native-grid comparison. Data tooling supports cohort assignment, duplicate handling and modality-specific preparation. |
| Model training and inference | The team trained separate CT and T2 MRI nnU-Net v2 models. Frozen routes select compatible inputs and model bundles. TotalSegmentator is supported as a separate baseline. |
| Evaluation | NumPy and SciPy support case-level Dice and 95th-percentile Hausdorff distance (HD95). Case accounting distinguishes empty predictions, undefined surface distances and execution failures. |
| Review | A Python CLI exports standalone HTML reports with slice overlays and 3D surfaces. The local web studio uses FastAPI and browser JavaScript. Surface extraction uses scikit-image. |

Core modules live in `src/pansegai/`. Example route configurations in `configs/examples/` show where to supply separately authorized model bundles and manifests.

## Evaluation

The team tuned models on development folds and recorded final results on separate locked internal cohorts. The CT ensemble averaged probabilities from three model folds before producing a mask. The MRI evaluation used a frozen T2 pipeline and scored the same locked cases for both the team model and its fixed pretrained comparator.

| Internal benchmark | Cases scored | Mean Dice | Mean HD95 |
| --- | ---: | ---: | ---: |
| CT nnU-Net ensemble against the MSD Task07 pancreas-plus-tumour union reference | 56 | 0.844 | 7.50 mm |
| T2 MRI nnU-Net baseline against the pancreas organ reference | 76 | 0.837 | 7.73 mm |

These are aggregate results recorded during the capstone. The CT union reference and MRI organ reference define different targets. Both results are internal benchmarks. Performance on new institutions, scanners and acquisition protocols remains uncertain. PanSegAI was developed for research and engineering review. Clinical validation is outside its scope.

The synthetic workflow reproduces application behavior and metric calculation. Reproducing the recorded benchmarks requires authorized datasets, the frozen split manifests and original checkpoints. Those assets are distributed separately by their respective owners or rights holders where permitted.

## Haley Tran’s contributions

I helped design and implement data leakage checks, the MSD split and duplicate-handling safeguards, and MRI preparation and quality checks for nnU-Net. I contributed to segmentation evaluation, including physical-space metrics, out-of-fold checks and verification of recorded results. I also helped integrate model bundles into the CLI and review workflow and led packaging and regression QA for the handover.

The project was a team effort. Teammates contributed model training, experiments, data work, interface features and integration. The development history retains their original Git attribution.
