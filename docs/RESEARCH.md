# Research findings and interpretation

The question was whether a modality-specific pancreas workflow could transfer to other released sources while retaining inspectable case accounting. Development interventions, frozen evaluations and the delivered tool serve different purposes. The project reports completed negative studies and failures alongside favourable results.

## Delivered checkpoints

The client package selects one checkpoint per modality: CT200 fold 0 and MRI100 baseline fold 1. Separate Kaggle GPU evaluations bound these exact checkpoints to the locked internal cases and reused the verified comparator outputs.

| Internal held-out evaluation | Pairs | nnU-Net Dice | Comparator Dice | Paired difference | Conditional 95% interval |
|---|---:|---:|---:|---:|---|
| CT200 fold 0 | 56 | 0.8429 | 0.7864 | +0.0566 | [+0.0336, +0.0816] |
| MRI baseline fold 1 | 76 | 0.8266 | 0.3096 | +0.5171 | [+0.4779, +0.5547] |

These are fixed-checkpoint, same-case comparisons. They do not establish external generalisation, Windows CPU equivalence or client-machine acceptance. The saved metadata did not expose the actual execution-image digest; that verification gap remains.

## External CT: reference and cohort matter

On AMOS CT260, the research ensemble averaged 0.6639 versus 0.8127 for TotalSegmentator (paired difference −0.1488). On CPTAC-PDA CT42, the means were 0.8203 versus 0.7617 for the pancreas–tumour union (difference +0.0587). The predeclared gland-only reference reused those same 42 predictions and gave +0.0510.

MSD development used a pancreas–tumour union, while AMOS supplies its pancreas annotation. Mapping an integer label to binary foreground establishes the scoring label, not anatomical or acquisition equivalence. CPTAC's released pancreas/tumour annotations permit a closer target definition. However, the studies differ in cases, acquisition, annotation and composition, so the reversal cannot identify a causal compatibility effect.

CPTAC was an additional follow-up selected after reviewing AMOS outcomes. All publisher CPTAC cases were fixed before new predictions, excluding the publisher's MSD-derived cases. AMOS remains the original comparison. Both primary profiles are descriptive; no confidence interval was added retrospectively. AMOS budget amendments, reused successes, prior unknown histories and unwaived execution deviations remain disclosed in the aggregate summary.

## External MRI: transfer and a complete stress-test failure

The T2-trained research ensemble led on source-defined T2 Cyst-X173: mean Dice 0.8860 versus 0.4314, paired difference +0.4547, conditional 95% interval [+0.4279, +0.4837]. The fixed sensitivity and IU/EMC views reuse these predictions. The centre names are absent from the development list and exact-image screening found no matches; these checks do not certify patient or upstream pretraining independence.

The paediatric T2 follow-up scored 56 fixed released cases from one centre, balanced between controls and pancreatitis: 0.7336 versus 0.3688, paired difference +0.3647. Its primary result is descriptive. The separately planned supplementary paired interval [+0.2865, +0.4353] is exploratory and conditional on the observed 28/28 strata. It is not a multicentre replication or a prevalence estimate.

AMOS MRI51 produced zero Dice for every nnU-Net case: 22 empty predictions and 29 nonempty predictions with zero overlap. TotalSegmentator averaged 0.7555. Identity, label-10-to-binary mapping, native geometry and scoring checks did not reproduce a pairing or gross alignment defect. The released cases' MRI sequences remain unverified. Acquisition mismatch is a plausible hypothesis, not an established cause; the comparator's broader MRI scope does not prove the sequence of these scans or explain the failure causally.

![Separate cohort/reference comparisons, with recorded intervals only where specified](images/research-paired-comparisons.svg)

*Each row is a separate analysis. PedPanSeg’s supplementary interval is exploratory. AMOS and CPTAC have no confidence interval. Cohort differences do not identify causal compatibility effects.*

## What makes the comparison inspectable

- Same-case pairing and fixed reference definitions; differences are calculated before rounding.
- Complete expected case accounting. Technical failures remain unknown; successful empty masks retain Dice zero.
- Explicit denominators for undefined boundary distances.
- Conditional bootstrap intervals are retained only where the original analysis specifies them; IQR and case variation are not confidence intervals.
- Cohorts and model identities remain separate; no pooled mean or universal superiority claim.
- Frozen model/preprocessing choices are not tuned on external outcomes.
- Execution deviations, source uncertainty and negative results remain visible.

## Reproduce this public presentation

Open `results/index.html` locally, or redraw it from `results/summary.json`:

```bash
python docs/results/render_public_viewer.py --data docs/results/summary.json --out outputs/results
```

The renderer uses the Python standard library. It reproduces the presentation of published aggregates and recorded intervals, not fresh inference or an independent replay of private case-level scores. The controlled course archive retains the case-score/contract replay; some original pilot exports and source records remain access-dependent.

Regenerate both portfolio SVGs with `python scripts/render_portfolio_figures.py`. Their source is the same full-precision aggregate JSON; this does not recompute case-level statistics.
