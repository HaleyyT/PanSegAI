"""Cancellation must stop the predictor and its worker process group."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from pansegai.inference.cancellation import RunCancellation, InferenceCancelled


def test_cancel_before_spawn(monkeypatch):
    control = RunCancellation()
    control.event.set()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("Cancelled run spawned a worker"))
    with pytest.raises(InferenceCancelled):
        control.run([sys.executable, "-c", "pass"], env=os.environ.copy())


def test_success_and_failure_keep_diagnostics():
    control = RunCancellation()
    assert control.run([sys.executable, "-c", "print('done')"], env=os.environ.copy()).stdout.strip() == "done"
    with pytest.raises(subprocess.CalledProcessError) as error:
        control.run([sys.executable, "-c", "import sys; print('failure', file=sys.stderr); sys.exit(3)"], env=os.environ.copy())
    assert error.value.returncode == 3
    assert "failure" in error.value.stderr


@pytest.mark.skipif(os.name != "posix", reason="Linux/macOS process groups")
def test_cancellation_kills_descendant_even_if_parent_exits(tmp_path):
    ready = tmp_path / "ready"
    child = "import signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); pathlib.Path(" + repr(str(ready)) + ").write_text('ready'); time.sleep(30)"
    parent = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c'," + repr(child) + "]); time.sleep(30)"
    control = RunCancellation()
    with ThreadPoolExecutor() as pool:
        future = pool.submit(control.run, [sys.executable, "-c", parent], env=os.environ.copy())
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(.02)
            assert ready.exists()
        finally:
            control.event.set()
        # communicate cannot finish while the surviving child holds its pipe.
        # The TERM-ignoring descendant must be killed as well as the parent.
        with pytest.raises(InferenceCancelled):
            future.result(timeout=6)
