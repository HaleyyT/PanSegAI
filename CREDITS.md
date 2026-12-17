# Contributions and credits

PanSegAI was developed by an eight-member University of Sydney COMP3888 capstone team in 2026. Hosting this portfolio copy on Haley Tran's account does not imply sole authorship.

## Haley Tran

- Reviewed and reconciled MSD Task07 CT audit, duplicate controls, pancreas–tumour target semantics and the 223-development/56-held-out split, retaining Dilon's audit/merge and Ansh's CT training credit.
- Implemented the approved PanSegData T2 MRI preprocessing and governance workflow, including image–mask geometry, source, label and duplicate controls for the 300-development/76-held-out cohort.
- Ran MRI folds 0 and 1 and consolidated the three-fold analysis; Dilon executed fold 2.
- Implemented and analysed CT resolution/foreground-sampling and MRI acquisition/intensity experiments, including per-case harms and source-group limitations.
- Prepared and coordinated internal and external nnU-Net/TotalSegmentator evaluations for CT56, MRI76, Cyst-X173, AMOS CT260/MRI51, CPTAC42 and PedPanSeg56.
- Checked case accounting, paired arithmetic, checkpoint binding and execution lineage; investigated the AMOS MRI zero-Dice result and preserved unresolved acquisition questions and negative outcomes.
- Collaborated with Ansh on delivered-checkpoint reconciliation, model integration, CPU workflows, offline reporting, viewer integration, release QA and handover materials.
- Prepared reproducible analysis/figure tools and reconciled report, source and artifact evidence.

## Team

| Contributor | Selected documented work |
|---|---|
| Ansh Gupta | CT preprocessing and training; training-budget and intervention studies; baseline/output review; CLI/web routing, Studio, viewer refinements and Windows packaging. |
| Dilon Hewamanna | MSD audit and label-merging implementation; shared MRI fold-2 execution. |
| Saima Sadia Barat | Preprocessing and evaluation execution; fixed-threshold CT component removal and MRI boundary-band experiments. |
| Yuqi (Vickie) Tian | AMOS audit, software research, CLI/GUI prototypes, technical reviews and shared execution. |
| Ulziikhishig Battulga | Dataset planning/fingerprinting, MRI pilot and weakness review, routing QA and provenance integration. |
| Melika Yasrebi | Dataset profiling/metadata research, output review, interface workstream discussions and architecture/report documentation. |
| Mitchell Lynd | Dataset research, Cyst-X recommendation and CT/MRI out-of-fold coverage checks. |

## Adopted research software

The project builds on [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator). The project contribution concerns workflow integration, data controls, controlled experiments, evaluation and review tooling; it does not claim to have invented these model architectures.
