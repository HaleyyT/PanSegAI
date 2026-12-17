# Public testing scope

Use Python 3.11. Install the project development/web dependencies. The optional nnU-Net and CPU PyTorch dependencies enable additional synthetic framework checks.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,web,nnunet]"
python -m pytest tests/unit tests/acceptance -m "not gpu and not slow and not controlled_assets"
node --test tests/unit/*.cjs
```

The public check exercises synthetic input and geometry controls, native-mask I/O, routing, interruption handling, worker controls, reports, surfaces, CLI behaviour and offline browser controls. Legacy review tests generate temporary fixture volumes; no clinical fixture is committed. The public example also uses generated data and no trained predictor.

The original full-package support-integrity test is explicitly marked `controlled_assets`: its authentic source hashes and clinical/audit metadata belong to the controlled submission and are not recreated or replaced by synthetic evidence. Root-level controlled-study test sources are retained for inspection but are outside the public CI selection. They can require omitted manifests, case tables or source records. No failed scientific gate is waived by this scope.

The original release workflow is archived at `upstream_workflows/release-qa.yml`. Its tag/version expression remains covered by unit tests, while it is not installed as an active public packaging workflow for the undistributed client bundle.

Current public CI results apply to this source snapshot and test selection. Historical assessment test counts, coverage, native Windows observations and predictive-accuracy reports retain their original scope. They are not new passes produced by publishing this repository.

## Local snapshot verification

On Python 3.11.16/macOS, the public selection passed 828 tests, with nine native-Windows skips and two GPU/controlled-asset deselections. All six Node test files passed. The generated-data report and aggregate renderer ran successfully. These are local snapshot observations; consult the Actions badge for the hosted run.
