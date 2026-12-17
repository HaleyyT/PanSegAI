# PanSegAI

**CT and T2 MRI pancreas segmentation: reproducible evaluation, guarded inference and offline 3D review.**

[![Public source checks](https://github.com/HaleyyT/PanSegAI/actions/workflows/public-source.yml/badge.svg)](https://github.com/HaleyyT/PanSegAI/actions/workflows/public-source.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Research software](https://img.shields.io/badge/Use-research_only-7B6BC9)

PanSegAI is a University of Sydney capstone team project that connects pancreas segmentation research to a usable local review workflow. It combines modality-specific nnU-Net models, a TotalSegmentator comparison, native-space NIfTI exports, provenance checks, and a self-contained HTML viewer with slice navigation, overlays and interactive 3D surfaces.

This public portfolio snapshot is based on the final submitted **software 0.3.8 / Windows client 0.5.0 build 6**. It contains source code and aggregate research results. Trained weights, clinical images, reference masks, case-level research exports, private review records and the private repository's history are excluded. Clinical use is outside the project's scope.

## Start here

| Explore | Open |
|---|---|
| My role and team attribution | [Contributions and credits](CREDITS.md) |
| Architecture and design decisions | [Architecture](docs/ARCHITECTURE.md) |
| Install and inspect the software | [Getting started](docs/GETTING_STARTED.md) |
| Run the viewer using generated data | [Synthetic review example](examples/synthetic_review.py) |
| Inspect the completed comparisons | [Research findings](docs/RESEARCH.md) and [aggregate results viewer](docs/results/index.html) |
| Check public distribution boundaries | [Source provenance](PUBLIC_SOURCE_PROVENANCE.md) and [third-party notices](THIRD_PARTY_NOTICES.md) |

## What I contributed

I worked across data governance, MRI preprocessing and training, CT/MRI intervention experiments, internal and external evaluation, failure investigation, and product integration. My work included frozen cohort and split controls; duplicate, label and geometry checks; case-paired comparisons; and explicit preservation of failures and execution limitations. With Ansh Gupta, I contributed to model-bundle integration, CPU workflows, offline reporting, viewer integration, release review and submission verification.

This is shared team work. Ansh led substantial CT training, CLI/web integration and Windows packaging; Dilon executed MRI fold 2; other members contributed dataset research, audits, experiments, interface work and reviews. See [credits](CREDITS.md) for the full team.

## Engineering features

- CT and MRI model routing with explicit acquisition declarations and input checks.
- Selected nnU-Net checkpoints or TotalSegmentator backends; reference labels enter the evaluation path separately.
- Native-grid output and metadata binding, protected output paths and model/input checks.
- Local CLI/web workflows with worker management and interruption handling.
- A standalone HTML report with all axial slices, prediction/reference overlays, opacity controls and physical-space 3D viewing.
- Synthetic regression tests for malformed inputs, geometry, exported reports, routing and execution controls.

## Results at a glance

Dice ranges from 0 to 1; higher is better. Differences below are computed on the same cases, before rounding. Each row is a separate comparison.

| Model identity and cohort | Pairs | nnU-Net | TotalSegmentator | Paired difference |
|---|---:|---:|---:|---:|
| Delivered CT200 fold 0 — internal held-out | 56 | 0.8429 | 0.7864 | +0.0566 |
| Delivered MRI100 fold 1 — internal held-out | 76 | 0.8266 | 0.3096 | +0.5171 |
| Research MRI ensemble — Cyst-X T2 | 173 | 0.8860 | 0.4314 | +0.4547 |
| Research CT ensemble — AMOS pancreas | 260 | 0.6639 | 0.8127 | −0.1488 |
| Research CT ensemble — CPTAC-PDA union | 42 | 0.8203 | 0.7617 | +0.0587 |
| Research MRI ensemble — AMOS, sequence unverified | 51 | 0.0000 | 0.7555 | −0.7555 |

The external findings show cohort-dependent transfer. Cyst-X source-defined T2 results do not establish universal MRI generalisation; AMOS MRI remains a reported stress-test failure with an unresolved cause. The CT comparisons use different released reference definitions. CPTAC was selected after the AMOS findings. Neither comparison isolates acquisition or label compatibility as a cause. Original runtime deviations remain unwaived. Research ensemble accuracy is separate from the delivered single-checkpoint results and from Windows/CPU acceptance.

![Delivered-checkpoint paired Dice differences with conditional 95% intervals](docs/images/delivered-paired-comparisons.svg)

*Exact delivered checkpoints on internal held-out cases; intervals retain the original conditional scope. These GPU evaluations are separate from CPU/Windows acceptance.*

[Detailed findings, intervals and limitations](docs/RESEARCH.md) · [Full-precision aggregate JSON](docs/results/summary.json)

## Quick local check

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,web]"
python -m pansegai.cli.main --help
```

On Windows, activate with `.venv\Scripts\Activate.ps1`.

Platform notes: [Windows](docs/deployment/client/windows.md), [macOS](docs/deployment/client/macos.md), [Linux](docs/deployment/client/linux.md).

For a visual demonstration using entirely generated data:

```bash
python examples/synthetic_review.py --out outputs/synthetic-review.html
```

Open the resulting HTML locally. It demonstrates report/export behaviour and contains **no trained-model inference or medical data**. Real inference requires separately authorised weights and inputs; the original full client package is distributed privately.

## Source layout

```text
src/pansegai/       CLI, web, inference, preprocessing, evaluation and visualisation
scripts/           Research and packaging implementation
configs/           Protocol and configuration schemas
experiments/       Experimental implementations and inherited-code notices
notebooks/         Training/preprocessing sources with outputs removed
tests/             Synthetic tests and controlled-study test sources
examples/          Generated-data viewer demonstration
docs/              Architecture, setup, research interpretation and aggregate results
```

The original research tests can require controlled case manifests or assets omitted from this public copy. The public CI selection and its validation scope are documented in [testing](docs/TESTING.md). Original assessment QA counts are historical evidence and are not substituted for this repository's current checks.

## Licence and attribution

Project source metadata declares MIT; see [LICENSE](LICENSE). Inherited nnU-Net implementations retain their Apache-2.0 notices. Dataset licences and pretrained-model terms are separate. This source licence grants no rights to undistributed clinical data or model assets.
