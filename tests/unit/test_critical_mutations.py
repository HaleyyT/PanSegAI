"""A broken mutation runner must not report false assurance."""
import subprocess

import pytest

from scripts.client_demo import critical_mutations as mutation


@pytest.mark.parametrize('code,body,expected', [
    (0, '<testcase/>', 'SURVIVED'),
    (1, '<testcase><failure type="AssertionError"/></testcase>', 'KILLED'),
    (1, '<testcase><failure type="Failed"/></testcase>', 'KILLED'),
    (1, '<testcase><failure type="ValueError"/></testcase>', 'INVALID'),
    (1, '<testcase><error type="ImportError"/></testcase>', 'INVALID'),
    (0, '<testcase><skipped/></testcase>', 'INVALID'),
    (0, '', 'INVALID'),
    (124, '<testcase><failure type="AssertionError"/></testcase>', 'INVALID'),
    (5, '', 'INVALID'),
])
def test_only_real_assertion_failures_kill_mutants(tmp_path, code, body, expected):
    path = tmp_path / 'junit.xml'
    path.write_text('<testsuite>' + body + '</testsuite>')
    assert mutation.classify(code, path) == expected


def test_missing_and_malformed_reports_are_not_kills(tmp_path):
    path = tmp_path / 'junit.xml'
    assert mutation.classify(1, path) == 'INVALID'
    path.write_text('not xml')
    assert mutation.classify(1, path) == 'INVALID'


def test_pytest_failure_type_property_is_required_when_xml_omits_type(tmp_path):
    path = tmp_path / 'junit.xml'
    path.write_text('<testsuite><testcase><failure>assert False</failure></testcase></testsuite>')
    assert mutation.classify(1, path) == 'INVALID'
    path.write_text('<testsuite><testcase><properties><property name="mutation_failure_type" '
                    'value="AssertionError"/></properties><failure>assert False</failure></testcase></testsuite>')
    assert mutation.classify(1, path) == 'KILLED'


def test_all_selected_mutants_are_unique_syntactically_valid_and_test_bound():
    assert len(mutation.MUTATIONS) == len({m.name for m in mutation.MUTATIONS}) == 17
    for m in mutation.MUTATIONS:
        source = (mutation.ROOT / m.module).read_text()
        assert source.count(m.before) == 1, m.name
        compile(source.replace(m.before, m.after, 1), m.module, 'exec')
        file, function = m.test.split('::')
        assert f'def {function}(' in (mutation.ROOT / file).read_text()


def test_execution_timeout_is_invalid_not_killed(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired('pytest', 1)
    monkeypatch.setattr(mutation.subprocess, 'run', timeout)
    code, path = mutation.execute(tmp_path, ['test.py'], tmp_path, 'timeout', 1)
    assert code == 124
    assert mutation.classify(code, path) == 'INVALID'
    assert (tmp_path / 'timeout.log').is_file()


def test_invalid_runner_arguments_reject_without_overwrite(tmp_path):
    with pytest.raises(SystemExit) as exc:
        mutation.main(['--out', str(tmp_path), '--timeout', '0'])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        mutation.main(['--out', str(tmp_path)])
    assert exc.value.code == 2
