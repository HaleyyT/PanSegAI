# Acceptance suite lodged with the source

Run from the extracted software root, using its prepared client environment:

```bash
python run_tests.py
python run_tests.py --mutations
python -m pytest tests/acceptance -v
```

The first command runs the complete automated suite, not just the acceptance
folder. The second adds deliberate-defect checks; the third selects the
synthetic end-to-end acceptance tests. Full
setup and the actual-machine sign-off procedure are in
[QA_AND_ACCEPTANCE.md](../../docs/deployment/QA_AND_ACCEPTANCE.md).

Direct evidence navigation: [acceptance contracts](test_client_contract.py),
[unit and client regression suite](../unit), [full Python suite](..),
[CI workflow](../../.github/workflows/ci.yml),
[release QA workflow](../../.github/workflows/release-qa.yml),
[run instructions/appendix](../../docs/deployment/QA_AND_ACCEPTANCE.md).

## Acceptance requirement → executable evidence

| ID | Requirement | Automated test source |
|---|---|---|
| AT-01 | Correct source entry point and current CLI/bundle | `tests/unit/test_client_entrypoint.py`, `tests/unit/test_client_studio.py` |
| AT-02 | Asset SHA and frozen checkpoint/runtime identity | `tests/unit/test_client_asset_distribution.py`, `tests/unit/test_frozen_integration.py`, `tests/unit/test_binding_edge_cases.py` |
| AT-03 | Known CT/MRI route only; uncertainty/conflict refuses | `tests/unit/test_cli_routing.py`, `tests/unit/test_modality_routing.py`, `tests/unit/test_cli_edge_matrix.py` |
| AT-04 | Invalid/4D/nonfinite/irregular geometry refuses | `tests/unit/test_inference_io.py`, `tests/unit/test_geometry.py`, `tests/unit/test_general_uploads.py` |
| AT-05 | Native binary mask, metadata hashes, real file IO | `tests/acceptance/test_client_contract.py`, `tests/unit/test_inference_runner.py` |
| AT-06 | Existing output preservation and cancellation | `tests/unit/test_cancellation.py`, `tests/unit/test_client_cli.py`, `tests/unit/test_client_studio.py` |
| AT-07 | No reference → no invented accuracy; correct scoring | `tests/unit/test_client_entrypoint.py`, `tests/unit/test_metrics.py`, `tests/unit/test_saved_run_acceptance.py` |
| AT-08 | Offline viewer/slices/3D/report links | `tests/unit/test_offline_report.py`, `tests/unit/test_visualization_surface.py`, `tests/unit/*.cjs` |
| AT-09 | Offline execution/download guards and fixed recipe | `tests/unit/test_worker_boundaries.py`, `tests/unit/test_packaged_pretrained.py`, `tests/unit/test_client_release_workflow.py` |
| AT-10 | Synthetic CPU ML nonzero finite gradients, exact SGD parameter update, reduced fixture loss, gradient reset | `tests/acceptance/test_client_contract.py::test_cpu_model_forward_backward_is_finite_and_shape_preserving` |
| AT-11 | Report failures/skips honestly; enforce ≥90% | `tests/unit/test_qa_runner.py`, `run_tests.py`, `.github/workflows/ci.yml` |
| AT-12 | Build/install/CLI in a nonroot offline container | `Dockerfile`, CI `docker-smoke`, QA `--docker` |
| AT-13 | Release contents, pinned private assets kept separate | `tests/unit/test_client_asset_distribution.py`, `.github/workflows/release-qa.yml` |
| AT-14 | Critical tests detect selected deliberately broken logic; baseline must pass; infrastructure errors never count as detection | `scripts/client_demo/critical_mutations.py`, `tests/unit/test_critical_mutations.py` |
| AT-15 | Exact runtime/Dice boundaries, receipt corruption, changed input blocked before backend, output created during inference preserved | `tests/unit/test_quality_contracts.py` |
| AT-16 | One-command bundle discovery/extraction, safe paths and pinned hashes, resume only owned environments, linked OS guides | `tests/unit/test_bundle_setup.py`, `tests/unit/test_client_start.py`, `tests/unit/test_setup_portability.py` |
| AT-17 | Public Docker configuration isolation, local daemon only, no credential/TLS changes | `tests/unit/test_docker_build.py` |
| AT-18 | Exact `pansegai <input> --out <dir>` after setup; owned automatic route binding, CT/MRI native outputs, CPU-only conflicts, stale setup/route/model rejection, offline parent/worker guard and child-terminal isolation | `tests/unit/test_managed_command.py` |
| AT-19 | Shared direct/guided JSON+CSV receipts; saved-output verification, failed-run status, no overwrite and explicit units/reference guards | `tests/unit/test_run_records.py`, `tests/unit/test_client_release_workflow.py` |
| AT-20 | One-command handover check, no automatic sign-off, explicit skipped/unrequested gates, failure/timeout/cancellation preservation and evidence ZIP without model/pixel files | `tests/unit/test_handover_acceptance.py`, `scripts/client_demo/acceptance.py` |

These are real executable acceptance checks over synthetic inputs and adapter
boundaries. Mocked predictors are explicitly labelled; they are not evidence of
the delivered trained model's accuracy, real CUDA execution or clinical safety.
JUnit XML contains each actual test name/result and skip reason. The manual
client-machine checklist is required in addition, not automatically satisfied
by these files. Failed/unavailable checks must remain in the evidence.

`--mutations` adds a bounded challenge of 24 hand-selected software defects in
disposable copies, not an exhaustive whole-project mutation score. Each selected
defect must be caught by an assertion in a named test after a green baseline.
Keep `mutations/summary.json`, logs and JUnit with the coverage evidence. See the
QA guide for definitions and limitations; do not infer clinical accuracy or
hardware equivalence from synthetic test results.

## Report appendix text / reproducibility instructions

The full automated acceptance suite is stored in the project's GitHub repository
under `tests/acceptance`, with supporting client regression tests under
`tests/unit`. The supplied source software ZIP includes the same test sources,
`run_tests.py`, dependency instructions and the acceptance matrix. From the
extracted root run the prepared environment's Python followed by `run_tests.py`.
On macOS/Linux use `.venv-client/bin/python run_tests.py`; on Windows use
`.venv-client\Scripts\python.exe run_tests.py`. See the linked QA guide for QA
tool setup before offline use. Each invocation creates a new timestamped report
folder with a summary, test logs, JUnit XML and HTML/XML/JSON Python coverage.
The coverage gate is ≥90% combined line/branch coverage; the report states the
actual measured value, scope, failures and skips. No accuracy or clinical claim
is inferred from coverage. Cite the exact committed suite URL, source ZIP hash
and the specific generated evidence folder when reporting the achieved result.

Do not paste a generic “all tests passed” claim into the report. Replace it with
the actual counts/platform/date/coverage and outstanding acceptance items from
the final evidence. Link the appendix from the Quality of Work section so the
reader can locate instructions and corresponding GitHub tests directly.
