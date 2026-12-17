# Public source provenance

This is a fresh public source snapshot derived from the final submitted PanSegAI software. It is not a fork containing the private university repository's history.

- Submitted software: 0.3.8; Windows client: 0.5.0 build 6.
- Submitted upstream tag: `v0.3.8-windows.0.5.0-build6.20261103`.
- Submitted upstream commit: `0c055118601dd16bf6187965892cd17c2cfe95ea`.
- Upstream main observed during preparation: `0d12f8d313347a5792d3f85c242b479553d7ede8`.
- Aggregate results snapshot: 6 November 2026.

## Public packaging changes

The public copy adds portfolio documentation, team attribution, a generated-data review example and a public CI selection. It removes notebook outputs and execution metadata, removes the private asset-download URL, and replaces the upstream repository ignore rules with a stricter source-only policy. Clinical fixtures, private reports/minutes, raw/case-level data exports, binaries and trained weights are excluded. The old static clinical-image prototype is excluded; the current upload/report viewer sources remain.

The public snapshot does not certify the original full clinical-data workflows without their controlled inputs. It does not change previously reported outcomes, checkpoint selection, case eligibility or the scientific analysis. A fresh synthetic test pass is software evidence only.

The original repository remains the historical source of team commits. Team credit is retained in [CREDITS.md](CREDITS.md); the author of this snapshot commit is not the sole author of the included source.
