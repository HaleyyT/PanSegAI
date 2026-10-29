"""Bounded, hand-selected mutation checks in a disposable synthetic-only copy.

This is NOT exhaustive/random mutation testing or a whole-project mutation score.
No repository source, installed package, model or private asset is modified.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
PROBE = '''import pytest
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    if call.when == 'call' and call.excinfo is not None:
        item.user_properties.append(('mutation_failure_type', call.excinfo.typename))
    yield
'''


@dataclass(frozen=True)
class Mutation:
    name: str
    module: str
    before: str
    after: str
    test: str


ENSEMBLE = 'src/pansegai/inference/mri_ensemble_check.py'
FROZEN = 'src/pansegai/inference/frozen.py'
RUNNER = 'src/pansegai/inference/runner.py'
ACCEPTANCE = 'src/pansegai/evaluation/acceptance.py'
LOCAL = 'src/pansegai/cli/local_setup.py'
ENTRY = 'src/pansegai/cli/entrypoint.py'
RECORDS = 'src/pansegai/cli/run_records.py'
HANDOVER = 'scripts/client_demo/acceptance.py'
MUTATIONS = (
    Mutation('sum-not-mean', ENSEMBLE, 'total += array.astype(np.float32) / 3',
             'total += array.astype(np.float32)', 'tests/unit/test_mri_ensemble_check.py::test_probability_mean_is_neither_mask_voting_nor_logit_mean'),
    Mutation('drop-third-fold', ENSEMBLE, 'for array in arrays:', 'for array in arrays[:2]:',
             'tests/unit/test_mri_ensemble_check.py::test_probability_mean_preserves_inputs_and_matches_independent_oracle'),
    Mutation('allow-invalid-probabilities', ENSEMBLE, "raise ValueError('Invalid fold class probabilities.')", 'pass',
             'tests/unit/test_mri_ensemble_check.py::test_invalid_probability_exports_fail'),
    Mutation('ignore-native-affine', ENSEMBLE, 'not np.allclose(saved.affine, source.affine, atol=1e-5, rtol=0)', 'False',
             'tests/unit/test_mri_ensemble_check.py::test_native_grid_errors_fail'),
    Mutation('allow-nonbinary-mask', ENSEMBLE, "raise ValueError('Prediction is not a binary pancreas mask.')", 'pass',
             'tests/unit/test_mri_ensemble_check.py::test_native_grid_errors_fail'),
    Mutation('allow-duplicate-checkpoints', ENSEMBLE, "raise ValueError('Ensemble checkpoints must be distinct.')", 'pass',
             'tests/unit/test_mri_ensemble_check.py::test_ensemble_members_must_match_snapshot'),
    Mutation('ignore-release-seal', FROZEN, 'if actual_digest not in {digest, LEGACY_ACCEPTED[modality]}:', 'if False:',
             'tests/unit/test_binding_edge_cases.py::test_frozen_unknown_seal_and_disabled_tta_reject'),
    Mutation('ignore-artifact-digest', FROZEN, "or _sha256_file(path) != asset['sha256']", '',
             'tests/unit/test_frozen_integration.py::test_sealed_identity_runtime_and_tampering'),
    Mutation('ignore-runtime-profile', FROZEN, 'if check_runtime and len(matches) != 1:', 'if False:',
             'tests/unit/test_frozen_integration.py::test_sealed_identity_runtime_and_tampering'),
    Mutation('allow-recipe-override', FROZEN, 'if arguments.disable_tta or arguments.fast or arguments.mri_review or arguments.mri_release_policy:', 'if False:',
             'tests/unit/test_binding_edge_cases.py::test_frozen_cli_rejects_recipe_overrides_before_inference'),
    Mutation('ignore-input-binding', RUNNER, 'if expected_input_sha256 is not None and input_sha256 != expected_input_sha256:', 'if False:',
             'tests/unit/test_quality_contracts.py::test_expected_input_hash_rejects_before_backend_and_preserves_input'),
    Mutation('remove-final-output-recheck', RUNNER, 'validate_output_paths(source_path, mask_path, overwrite=overwrite,)', 'None',
             'tests/unit/test_quality_contracts.py::test_output_created_during_inference_is_not_clobbered'),
    Mutation('ignore-saved-file-hash', ACCEPTANCE, "or digest(path)!=m[section]['sha256']", '',
             'tests/unit/test_quality_contracts.py::test_saved_receipt_rejects_specific_corruption'),
    Mutation('strict-runtime-boundary', ACCEPTANCE, 'runtime<=max_runtime_seconds', 'runtime<max_runtime_seconds',
             'tests/unit/test_quality_contracts.py::test_runtime_budget_boundary_is_inclusive'),
    Mutation('strict-dice-boundary', ACCEPTANCE, 'ok=score>=minimum_mask_dice', 'ok=score>minimum_mask_dice',
             'tests/unit/test_quality_contracts.py::test_device_dice_uses_overlap_not_voxel_accuracy_and_inclusive_threshold'),
    Mutation('voxel-accuracy-not-dice', ACCEPTANCE,
             'score=2*int((mask&other).sum())/denominator if denominator else 1.',
             'score=float(np.mean(mask==other))',
             'tests/unit/test_quality_contracts.py::test_device_dice_uses_overlap_not_voxel_accuracy_and_inclusive_threshold'),
    Mutation('empty-mask-penalty', ACCEPTANCE,
             'score=2*int((mask&other).sum())/denominator if denominator else 1.',
             'score=2*int((mask&other).sum())/denominator if denominator else 0.',
             'tests/unit/test_quality_contracts.py::test_device_dice_empty_and_full_masks_keep_denominator'),
    Mutation('ignore-managed-source-change', LOCAL,
             "or state.get('source_fingerprint') != source_fingerprint(root)", '',
             'tests/unit/test_managed_command.py::test_managed_damage_never_becomes_legacy_ct'),
    Mutation('ignore-managed-route-hash', LOCAL,
             "hashlib.sha256(route.read_bytes()).hexdigest() != pin['sha256']", 'False',
             'tests/unit/test_managed_command.py::test_managed_damage_never_becomes_legacy_ct'),
    Mutation('allow-managed-device-override', ENTRY, "any(d != 'cpu' for d in devices)", 'False',
             'tests/unit/test_managed_command.py::test_managed_conflicts_are_precise_and_fail_closed'),
    Mutation('omit-managed-route-injection', ENTRY, "*([] if explicit else ['--config', str(route)])", '*[]',
             'tests/unit/test_managed_command.py::test_managed_options_bind_cpu_without_shell_or_extra_user_arguments'),
    Mutation('allow-wrong-checkpoint-receipt', RECORDS,
             "metadata.get('backend', {}).get('checkpoint_sha256') != model['checkpoint_final_sha256']", 'False',
             'tests/unit/test_run_records.py::test_specific_saved_output_corruption_is_not_success'),
    Mutation('label-failed-run-successful', RECORDS, "'SUCCESS' if code == 0 else 'FAILED'", "'SUCCESS'",
             'tests/unit/test_run_records.py::test_direct_and_guided_records_share_schema_and_failed_runs_never_succeed'),
    Mutation('auto-approve-client-handover', HANDOVER, "'full_client_acceptance':False", "'full_client_acceptance':True",
             'tests/unit/test_handover_acceptance.py::test_one_command_runs_only_declared_scope_and_never_certifies_client'),
)


def classify(returncode, junit):
    """Only assertion-detected defects count. Import errors/timeouts never kill a mutant."""
    try:
        cases = list(ET.parse(junit).getroot().iter('testcase'))
    except (OSError, ET.ParseError):
        return 'INVALID'
    if not cases or any(c.find('error') is not None or c.find('skipped') is not None for c in cases):
        return 'INVALID'
    failures = [(c, f) for c in cases for f in c.findall('failure')]
    if returncode == 0 and not failures:
        return 'SURVIVED'
    types = [next((p.get('value') for p in c.findall('./properties/property')
                   if p.get('name') == 'mutation_failure_type'), f.get('type', '')).split('.')[-1]
             for c, f in failures]
    if returncode == 1 and failures and all(t in {'AssertionError', 'Failed'} for t in types):
        return 'KILLED'
    return 'INVALID'


def execute(project, tests, output, name, timeout):
    junit = output / f'{name}.xml'
    command = [sys.executable, '-m', 'pytest', '-p', '_mutation_probe', '-q', '--strict-markers', '--strict-config',
               *tests, f'--junitxml={junit}']
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(project), str(project / 'src')]), PYTHONDONTWRITEBYTECODE='1',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg')
    for key in ('PYTEST_ADDOPTS', 'COVERAGE_PROCESS_START', 'COVERAGE_FILE', 'PANSEGAI_ROUTES_CONFIG', 'PANSEGAI_OFFLINE'):
        env.pop(key, None)
    with (output / f'{name}.log').open('w') as log:
        try:
            code = subprocess.run(command, cwd=project, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=timeout).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.write(str(exc))
            code = 124
    return code, junit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New evidence directory; never overwritten.')
    parser.add_argument('--timeout', type=int, default=90, help='Seconds per isolated test invocation.')
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error('Timeout must be positive.')
    output = args.out.expanduser().absolute()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error('Evidence directory already exists.')
    tests = sorted({m.test for m in MUTATIONS})
    files = {t.split('::')[0] for t in tests} | {'tests/conftest.py'}
    files |= {'tests/unit/test_client_start.py', 'tests/unit/test_client_release_workflow.py'}
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
              for name in sorted(files | {m.module for m in MUTATIONS})}
    report = {'schema_version': 1, 'status': 'FAIL', 'source_sha256': hashes,
              'scope': f'{len(MUTATIONS)} hand-selected software defects only; not exhaustive mutation coverage, model accuracy or hardware acceptance',
              'baseline': 'NOT_RUN', 'mutations': []}
    with TemporaryDirectory(prefix='pansegai-mutation-') as directory:
        project = Path(directory)
        (project / '_mutation_probe.py').write_text(PROBE)
        shutil.copytree(ROOT / 'src', project / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copytree(ROOT / 'scripts/client_demo', project / 'scripts/client_demo', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy2(ROOT / 'pyproject.toml', project / 'pyproject.toml')
        for name in files:
            destination = project / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)
        code, junit = execute(project, tests, output, 'baseline', args.timeout)
        report['baseline'] = 'PASS' if classify(code, junit) == 'SURVIVED' else 'FAIL'
        if report['baseline'] == 'PASS':
            for mutation in MUTATIONS:
                path = project / mutation.module
                original = path.read_text()
                result = {'name': mutation.name, 'module': mutation.module, 'test': mutation.test,
                          'before': mutation.before, 'after': mutation.after, 'status': 'INVALID'}
                try:
                    if original.count(mutation.before) != 1:
                        raise ValueError('Mutation anchor must occur exactly once; source changed.')
                    changed = original.replace(mutation.before, mutation.after, 1)
                    compile(changed, str(path), 'exec')
                    path.write_text(changed)
                    code, junit = execute(project, [mutation.test], output, mutation.name, args.timeout)
                    result.update(status=classify(code, junit), exit_code=code)
                except (ValueError, SyntaxError) as exc:
                    result['reason'] = str(exc)
                finally:
                    path.write_text(original)
                report['mutations'].append(result)
                print(f'{mutation.name}: {result["status"]}', flush=True)
    report['repository_sources_unchanged'] = all(hashlib.sha256((ROOT / n).read_bytes()).hexdigest() == h for n, h in hashes.items())
    report['killed'] = sum(m['status'] == 'KILLED' for m in report['mutations'])
    report['total_selected'] = len(MUTATIONS)
    if report['baseline'] == 'PASS' and report['killed'] == len(MUTATIONS) and report['repository_sources_unchanged']:
        report['status'] = 'PASS'
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Targeted mutation {report["status"]}: {report["killed"]}/{len(MUTATIONS)} detected; {output}', flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
