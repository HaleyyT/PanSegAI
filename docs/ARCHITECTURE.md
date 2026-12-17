# Architecture

PanSegAI joins a local application workflow to a separately controlled research workflow. The team implemented routing, input/output protection, provenance, process controls and review/export integration around adopted predictors.

```mermaid
flowchart LR
    A[CLI / local web interface] --> B[3D NIfTI + declared modality]
    B --> C[Validate shape, finite values, geometry and output paths]
    C --> D{Selected backend}
    D --> E[nnU-Net: CT fold 0 / T2 MRI fold 1]
    D --> F[TotalSegmentator CT / MRI]
    E --> G[Native-grid binary mask + run metadata]
    F --> G
    G --> H[Offline HTML: slices, overlays and physical-space 3D]
    G --> I[Separate evaluation scorer]
    R[Authorised evaluation reference + frozen case contract] --> I
    I --> J[Per-case metrics and paired analysis]
    classDef interface fill:#EAF7F7,stroke:#248D96,color:#183849
    classDef model fill:#F1EDFC,stroke:#7C69C7,color:#183849
    classDef evidence fill:#FDF3DF,stroke:#B18A3E,color:#183849
    class A,B,C,H interface
    class D,E,F,G model
    class R,I,J evidence
```

## Boundaries that matter

- Online dependency/asset preparation is separate from later offline inference and review.
- Acquisition declarations and supplied metadata route inputs; they do not independently verify an MRI sequence.
- Project checkpoints and comparator models keep separate identities. The team controls worker execution; the predictors are adopted research software.
- Held-out evaluation references enter scoring separately from inference. Development training uses its own authorised reference labels.
- Native-space mask checks and physical-coordinate rendering connect the result to the input grid. A plausible surface does not establish segmentation accuracy.
- Cancellation and unresolved interruption state are execution concerns; successful process completion is separate from valid case accounting and predictive success.

## Code entry points

- `src/pansegai/cli/`: command entry points, Studio and execution controls.
- `src/pansegai/inference/`: predictor interfaces, I/O validation and frozen configuration checks.
- `src/pansegai/web/`: local service integration.
- `src/pansegai/visualization/`: surfaces, slice exports and self-contained reports.
- `src/pansegai/data/` and `preprocessing/`: audit and preprocessing controls.
- `src/pansegai/evaluation/`: metric and cohort/provenance contracts.
