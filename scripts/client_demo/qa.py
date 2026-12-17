"""Run local QA with preserved logs, coverage and explicit acceptance gaps."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]


def execute(name, command, output, env, timeout):
    """Record each stage, including missing executables and timeouts; never shell-expand."""
    started = time.monotonic()
    log = output / (name + '.log')
    print(f'Running {name}; log: {log}', flush=True)
    with log.open('w', encoding='utf-8') as stream:
        try:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=timeout)
            code = result.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            stream.write(str(exc) + '\n')
            code = 124 if isinstance(exc, subprocess.TimeoutExpired) else 127
    return {'name': name, 'status': 'PASS' if code == 0 else 'FAIL',
            'exit_code': code, 'seconds': round(time.monotonic() - started, 3),
            'command': command, 'log': log.name}


def junit_counts(path):
    root = ET.parse(path).getroot()
    cases = list(root.iter('testcase'))
    return {'tests': len(cases), 'skipped': sum(c.find('skipped') is not None for c in cases),
            'failures': sum(c.find('failure') is not None for c in cases),
            'errors': sum(c.find('error') is not None for c in cases)}


def assessment(stages, counts):
    if any(s['status'] == 'FAIL' for s in stages):
        return 'FAIL'
    if counts.get('tests', 0) == 0:
        return 'FAIL'
    if counts.get('skipped', 0) or any(s['status'] == 'NOT_EVALUATED' for s in stages):
        return 'PARTIAL'
    return 'PASS'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New report directory; never overwrites an earlier run.')
    parser.add_argument('--assets-dir', type=Path, help='Optional existing private assets; hash verification only.')
    parser.add_argument('--saved-run', type=Path, help='Optional real inference metadata for saved-run acceptance.')
    parser.add_argument('--max-runtime-seconds', type=float, help='Prospectively chosen acceptance budget for saved-run.')
    parser.add_argument('--docker', action='store_true', help='Also build/run the source-only CPU container (may download public dependencies).')
    parser.add_argument('--mutations', action='store_true', help='Also verify tests detect 24 selected defects in disposable source copies; no extra dependencies.')
    parser.add_argument('--strict', action='store_true', help='Exit nonzero for skips or any unevaluated optional gate.')
    parser.add_argument('--minimum-coverage', type=float, default=90.0, help='Combined line/branch coverage gate; default 90, not a clinical metric.')
    parser.add_argument('--timeout', type=int, default=1800, help='Maximum seconds per stage.')
    args = parser.parse_args(argv)
    if not math.isfinite(args.minimum_coverage) or not 0 <= args.minimum_coverage <= 100:
        parser.error('Coverage must be finite and between 0 and 100.')
    if args.timeout <= 0:
        parser.error('Timeout must be positive.')
    if args.max_runtime_seconds is not None and (not args.saved_run or not math.isfinite(args.max_runtime_seconds) or args.max_runtime_seconds <= 0):
        parser.error('A positive finite runtime budget requires --saved-run.')
    missing = [m for m in ('pytest', 'pytest_cov') if importlib.util.find_spec(m) is None]
    if missing:
        parser.exit(2, 'Missing QA dependencies: ' + ', '.join(missing) + '.\nUse the client Python environment. Before going offline, install requirements/client-qa.txt (or its separately prepared wheel cache). No packages were installed.\n')
    output = (args.out or ROOT / 'qa-results' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error('Report directory already exists; choose a new --out.')
    env = os.environ.copy()
    # Test source from this package, not another editable checkout. Keep runtime
    # offline guards out of dependency introspection; tests exercise them explicitly.
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT / 'src')])
    env['COVERAGE_FILE'] = str(output / '.coverage')
    env['MPLBACKEND'] = 'Agg'
    env['CUDA_VISIBLE_DEVICES'] = ''
    env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    for key in ('PYTEST_ADDOPTS', 'COVERAGE_PROCESS_START', 'PANSEGAI_ROUTES_CONFIG', 'PANSEGAI_OFFLINE'):
        env.pop(key, None)
    stages = []
    def run(name, command):
        result = execute(name, command, output, env, args.timeout)
        stages.append(result)
        return result
    def absent(name, reason):
        stages.append({'name': name, 'status': 'NOT_EVALUATED', 'reason': reason})
    python = sys.executable
    run('dependencies', [python, '-m', 'pip', 'check'])
    run('cli', [python, '-m', 'pansegai.cli.main', '--help'])
    run('pytest', [python, '-m', 'pytest', '-p', 'pytest_cov', 'tests',
        '-m', 'not gpu and not slow', '--strict-markers', '--strict-config',
        '--cov=pansegai', '--cov=scripts.client_demo.bundle_setup', '--cov=scripts.client_demo.client_start',
        '--cov=scripts.client_demo.docker_build', '--cov=scripts.client_demo.setup_client',
        '--cov=scripts.client_demo.acceptance',
        '--cov-branch', f'--cov-fail-under={args.minimum_coverage}',
        '--cov-report=term-missing', f'--cov-report=html:{output / "coverage"}',
        f'--cov-report=json:{output / "coverage.json"}',
        f'--cov-report=xml:{output / "coverage.xml"}', f'--junitxml={output / "pytest.xml"}'])
    node = shutil.which('node')
    if node:
        run('browser-controls', [node, '--test', *[str(p) for p in sorted((ROOT / 'tests/unit').glob('*.cjs'))]])
    else:
        stages.append({'name': 'browser-controls', 'status': 'FAIL', 'reason': 'Node.js 22+ required; install before offline use.'})
    if args.mutations:
        run('critical-mutations', [python, str(ROOT / 'scripts/client_demo/critical_mutations.py'),
                                  '--out', str(output / 'mutations')])
    if args.assets_dir:
        run('private-assets', [python, str(ROOT / 'scripts/client_demo/verify_assets.py'), '--assets-dir', str(args.assets_dir.expanduser().resolve())])
        run('model-runtime', [python, '-m', 'pansegai.cli.client', '--check', '--config',
                              str(args.assets_dir.expanduser().resolve() / 'handover/routes.json')])
    else:
        absent('private-assets', 'No private assets supplied; no model bytes checked.')
        absent('model-runtime', 'No private routes supplied; exact sealed client runtime not checked.')
    if args.saved_run:
        command = [python, '-m', 'pansegai.cli.main', 'verify-run', '--metadata', str(args.saved_run.expanduser().resolve()), '--output', str(output / 'saved-run.json')]
        if args.max_runtime_seconds is not None:
            command += ['--max-runtime-seconds', str(args.max_runtime_seconds)]
        run('saved-run', command)
    else:
        absent('saved-run', 'No real inference metadata supplied; synthetic tests are not real model acceptance.')
    if args.docker:
        tag = 'pansegai-qa:' + output.name.lower().replace('_', '-')[:48]
        if run('docker-build', [python, str(ROOT / 'scripts/client_demo/docker_build.py'), '--context', str(ROOT), '--tag', tag])['status'] == 'PASS':
            run('docker-smoke', ['docker', 'run', '--rm', '--network=none', '--read-only', '--tmpfs', '/tmp', tag, '--help'])
    else:
        absent('docker', 'Not requested; use --docker with a running daemon for build/run validation.')
    counts = {}
    try:
        counts = junit_counts(output / 'pytest.xml')
    except (OSError, ET.ParseError) as exc:
        stages.append({'name': 'test-report', 'status': 'FAIL', 'reason': str(exc)})
    status = assessment(stages, counts)
    summary = {'schema_version': 1, 'status': status, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.version, 'platform': platform.platform(), 'tests': counts, 'stages': stages,
        'pyproject_sha256': hashlib.sha256((ROOT / 'pyproject.toml').read_bytes()).hexdigest(),
        'minimum_combined_coverage': args.minimum_coverage,
        'scope': 'Source-package automated QA. Synthetic ML smoke is not trained-model accuracy or clinical validation.',
        'not_covered': ['GPU/slow tests excluded', 'No new real model inference or reference accuracy evaluation',
                        'CPU/CUDA equivalence, all-slice clinical review and human UI acceptance require separate evidence'],
        'strict': args.strict}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    (output / 'SUMMARY.md').write_text('# PanSegAI QA: ' + status + '\n\n' +
        '\n'.join(f'- {s["name"]}: {s["status"]}' for s in stages) +
        '\n\nOpen coverage/index.html for Python line/branch coverage. See summary.json and logs for scope and skips.\n'
        'A green automated stage is not clinical approval or complete client acceptance.\n', encoding='utf-8')
    print(f'QA {status}: {output / "SUMMARY.md"}', flush=True)
    return 1 if status == 'FAIL' or (args.strict and status != 'PASS') else 0


if __name__ == '__main__':
    raise SystemExit(main())
