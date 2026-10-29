"""QA orchestration failures must never become false-green acceptance."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
from scripts.client_demo import qa


def test_assessment_requires_tests_and_preserves_partial():
    assert qa.assessment([{'status': 'PASS'}], {'tests': 1}) == 'PASS'
    assert qa.assessment([{'status': 'PASS'}], {}) == 'FAIL'
    assert qa.assessment([{'status': 'NOT_EVALUATED'}], {'tests': 1}) == 'PARTIAL'
    assert qa.assessment([{'status': 'PASS'}], {'tests': 2, 'skipped': 1}) == 'PARTIAL'
    assert qa.assessment([{'status': 'FAIL'}], {'tests': 1}) == 'FAIL'


@pytest.mark.parametrize('error,code', [(FileNotFoundError('missing'), 127),
    (subprocess.TimeoutExpired(['fake'], 1), 124)])
def test_execution_records_errors(tmp_path, monkeypatch, error, code):
    def fail(*a, **k):
        raise error
    monkeypatch.setattr(qa.subprocess, 'run', fail)
    result = qa.execute('fixture', ['fake'], tmp_path, {}, 1)
    assert result['status'] == 'FAIL' and result['exit_code'] == code
    assert (tmp_path / 'fixture.log').is_file()


@pytest.mark.parametrize('argv', [['--minimum-coverage', 'nan'], ['--timeout', '0'],
    ['--max-runtime-seconds', '2'], ['--minimum-coverage', '101']])
def test_invalid_options_fail_before_execution(argv):
    with pytest.raises(SystemExit) as error:
        qa.main(argv)
    assert error.value.code == 2


def test_report_counts_all_suites(tmp_path):
    path = tmp_path / 'junit.xml'
    path.write_text('<testsuites><testsuite><testcase/><testcase><skipped/></testcase></testsuite><testsuite><testcase><failure/></testcase></testsuite></testsuites>')
    assert qa.junit_counts(path) == {'tests': 3, 'skipped': 1, 'failures': 1, 'errors': 0}


def test_current_studio_launcher_keeps_venv_python_path(tmp_path, monkeypatch):
    from scripts.client_demo import demo_release as demo
    source=tmp_path/'software';source.mkdir();(source/'pyproject.toml').write_text('[project]')
    assets=tmp_path/'assets';(assets/'handover').mkdir(parents=True)
    python=source/'.venv-client/bin/python';python.parent.mkdir(parents=True);python.write_bytes(b'synthetic')
    original=Path.resolve
    def resolve(path,*a,**kw):
        if path==python:pytest.fail('Resolving a venv interpreter can select its base Python')
        return original(path,*a,**kw)
    monkeypatch.setattr(Path,'resolve',resolve)
    calls=[]
    monkeypatch.setattr(demo.subprocess,'run',lambda command,**kw:calls.append((command,kw)) or SimpleNamespace(returncode=0))
    assert demo.main(['studio','--assets-dir',str(assets),'--source',str(source),'--python',str(python)])==0
    command,kwargs=calls[0]
    assert command==[str(python),'-m','pansegai.cli.main','client-studio','--config',str(assets/'handover/routes.json')]
    assert kwargs['env']['PANSEGAI_OFFLINE']=='1'


@pytest.mark.parametrize('strict,failed,expected', [(False, False, 0), (True, False, 1), (False, True, 1)])
def test_runner_summary_and_nonzero_propagation(tmp_path, monkeypatch, strict, failed, expected):
    monkeypatch.setattr(qa.importlib.util, 'find_spec', lambda name: True)
    monkeypatch.setattr(qa.shutil, 'which', lambda name: '/fake/node')
    def execute(name, command, output, env, timeout):
        assert 'PANSEGAI_ROUTES_CONFIG' not in env
        if name == 'pytest':
            (output / 'pytest.xml').write_text('<testsuite><testcase/></testsuite>')
        return {'name': name, 'status': 'FAIL' if failed and name == 'cli' else 'PASS'}
    monkeypatch.setattr(qa, 'execute', execute)
    output = tmp_path / 'report'
    assert qa.main(['--out', str(output)] + (['--strict'] if strict else [])) == expected
    report = json.loads((output / 'summary.json').read_text())
    assert report['status'] == ('FAIL' if failed else 'PARTIAL')
    assert (output / 'SUMMARY.md').is_file()
    with pytest.raises(SystemExit):
        qa.main(['--out', str(output)])


def test_mutation_option_is_recorded_and_failure_blocks_qa(tmp_path, monkeypatch):
    monkeypatch.setattr(qa.importlib.util, 'find_spec', lambda name: True)
    monkeypatch.setattr(qa.shutil, 'which', lambda name: '/fake/node')
    def execute(name, command, output, env, timeout):
        if name == 'pytest':
            for module in ['bundle_setup', 'client_start', 'docker_build', 'setup_client']:
                assert '--cov=scripts.client_demo.' + module in command
            (output / 'pytest.xml').write_text('<testsuite><testcase/></testsuite>')
        if name == 'critical-mutations':
            assert command[-2:] == ['--out', str(output / 'mutations')]
        return {'name': name, 'status': 'FAIL' if name == 'critical-mutations' else 'PASS'}
    monkeypatch.setattr(qa, 'execute', execute)
    assert qa.main(['--out', str(tmp_path / 'qa'), '--mutations']) == 1
    report = json.loads((tmp_path / 'qa/summary.json').read_text())
    assert report['status'] == 'FAIL'
    assert next(s for s in report['stages'] if s['name'] == 'critical-mutations')['status'] == 'FAIL'
