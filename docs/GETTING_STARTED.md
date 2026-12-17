# Getting started

Use Python 3.11. The application and tests can be inspected without downloading medical data or trained weights.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,web]"
python -m pansegai.cli.main --help
python examples/synthetic_review.py --out outputs/synthetic-review.html
```

On Windows, use `py -3.11 -m venv .venv` and `.venv\Scripts\Activate.ps1`.

The example generates idealised synthetic volumes in a temporary directory and exports a self-contained report. Its shapes and reported measurements are demonstration data, not anatomy or model efficacy. Open the output HTML locally. No network, GPU, training or pretrained predictor is used by the example.

For real research inference, obtain the appropriate weights and inputs through authorised sources, preserve the declared modality/reference definitions, and follow the CLI help. Model inference and acquisition metadata are not clinical authentication. The original client launchers expect the separately distributed asset carrier; the public repository does not supply it or a download URL.

Historical deployment docs and controlled-study test sources may name files that are intentionally absent from this public copy. Use this guide and [the testing scope](TESTING.md) for the public repository.
