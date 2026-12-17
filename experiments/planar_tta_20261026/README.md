# Fixed-checkpoint planar mirroring pilots

Melika's new study is **MRI_TTA_PLANAR**, fold0. Ansh's additional study is the separately registered **CT_TTA_PLANAR**, fold0. CT_FOCAL1 is already complete and is not assigned again. These are later development studies, not automatic changes to the demo release or final-test model.

The loss studies did not establish a consistent Dice gain: focal improved recall but missed the CT Dice threshold; boundary weighting increased false-positive volume; contrast worsened MRI Dice, precision and HD95; late averaging was essentially unchanged from its own raw final checkpoint. This motivates testing an inference-only change while holding learned weights and loss fixed. It does not prove that mirroring caused those failures.

Each pilot recomputes both arms under one pinned runtime. Control mirrors model axes0/1/2 (eight views); candidate mirrors only axes1/2 (four views). The unique coarse planned axis must be0, with spacing over1.5 times both other axes. Axis choice comes from frozen model plans, not native NIfTI axis names. A mismatch stops the run; do not search other axes.

The exact checkpoint, frozen fold0 validation cases, tile step0.5, Gaussian weighting, native export, target mapping and no-cleanup policy are fixed. No training, threshold changes, case exclusions, source-specific rescue, ensemble selection or protected evaluation occurs. The original modality-specific gates are retained. A pass requires a separate prospective confirmation before reviewed promotion.

## Melika: run MRI_TTA_PLANAR

Import `MRI_TTA_PLANAR.ipynb` from the generated handoff ZIP into a private Kaggle notebook. Enable Internet and T4 GPU. Attach exactly:

- `haleyyt/pansegai-mri-t2-protocol-preprocessing`
- `haleyyt/pansegai-mri-t2-fold-0-training`

The checkpoint must have SHA256 `4fea5a6e5dcf5cec301c00c304c51323997946eda771822d6e3d7a350c904408`. Model budget is100 completed epochs. The100 cases are the existing held-out DEVELOPMENT fold0. Access to both private inputs must be granted by their owner before execution; a notebook link alone does not grant input access. Melika's verified Kaggle account is `melikayas`; she was not in the project-group roster when checked26October.

Run all cells once in a fresh saved version. Preserve the complete Output. The run performs full-mirroring control inference, then planar inference, then paired scoring. Return the saved notebook URL/version, complete output archive, config and runtime receipt, both100-mask folders, `paired_evaluation.json`, `decision.json`, and `handoff.json`. Include every failure and unchanged/negative result. Do not restart only difficult cases with different settings.

## Ansh: run CT_TTA_PLANAR

The CT notebook uses the audited standard200 fold0 checkpoint SHA256 `dacddb3ebbd070f3832f2a8c806f3921eeccadf0eae0f52632e5d6d2ab637a9d`, available in the `control` folder of the completed late-average C output. Attach:

- `haleyyt/nnu-net-msd-task07-merged-preprocessing-output`
- `haleyyt/pansegai-msd-devonly-union-v1`
- `anshushi/pansegai-ct-lateavg21-c-dual-evaluation`

This tests the original standard200 weights, not the failed averaged weights. The75 DEV cases and fixed19-case low-recall group are unchanged. Do not consume quota reserved for MRI200 fold2 continuation; recheck remaining GPU time before submission.

## Source and validation

`planar.py` is the new inference-only orchestration. `vendor_ct` retains the frozen CT preflight, shared evaluator and segmented-budget model loader. `vendor_mri` contains the frozen MRI source checks, scorer and original gate; its fold restriction is prospectively set to the existing fold0. Protocols record checkpoint and upstream validation-method hashes. `runtime_bootstrap.py` restores the already used Python3.12.12/Torch2.10 CUDA12.8 runtime; it never changes the native notebook interpreter. The payload and source inventory are sealed before submission.

CPU contract checks are necessary but do not establish real Kaggle execution. Inspect the saved preflight and actual complete predictions before claiming either pilot completed. No teammate message has been sent automatically.
