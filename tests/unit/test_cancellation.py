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


def test_large_worker_diagnostics_are_bounded():
    result=RunCancellation().run([sys.executable,'-c',"print('x'*1200000); print('tail')"],env=os.environ.copy())
    assert result.stdout.startswith('[Earlier worker diagnostics truncated]')
    assert result.stdout.rstrip().endswith('tail')
    assert len(result.stdout)<1050000


@pytest.mark.skipif(os.name!='nt',reason='Native Windows job ownership')
@pytest.mark.parametrize('outcome',['crash','success','cancel'])
def test_windows_worker_tree_does_not_survive_parent_exit(tmp_path,outcome):
    import ctypes
    from ctypes import wintypes
    ready=tmp_path/'child-pid';release=tmp_path/'release'
    child="import os,pathlib,time; pathlib.Path("+repr(str(ready))+").write_text(str(os.getpid())); time.sleep(30)"
    parent=("import subprocess,sys,time,pathlib,ctypes; subprocess.Popen([sys.executable,'-c',"+repr(child)+"]); "
            "\nwhile not pathlib.Path("+repr(str(release))+").exists(): time.sleep(.01)\n"
            +("ctypes.windll.kernel32.ExitProcess(0xC0000005)" if outcome=='crash' else "sys.exit(0)"))
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    control=RunCancellation();handle=None
    with ThreadPoolExecutor() as pool:
        future=pool.submit(control.run,[sys.executable,'-c',parent],env=os.environ.copy())
        try:
            deadline=time.monotonic()+10
            while not ready.exists() and time.monotonic()<deadline:time.sleep(.02)
            assert ready.exists(),'Worker did not create its child'
            handle=kernel.OpenProcess(0x100000,False,int(ready.read_text()))
            assert handle
            assert kernel.WaitForSingleObject(handle,0)==258
            started=time.monotonic()
            if outcome=='cancel':control.event.set()
            else:release.write_text('go')
            if outcome=='crash':
                with pytest.raises(subprocess.CalledProcessError) as error:future.result(timeout=5)
                assert error.value.returncode==0xC0000005
            elif outcome=='cancel':
                with pytest.raises(InferenceCancelled):future.result(timeout=5)
            else:assert future.result(timeout=5).returncode==0
            assert time.monotonic()-started<5
            assert kernel.WaitForSingleObject(handle,2000)==0,'Owned grandchild survived'
        finally:
            control.event.set()
            if handle:kernel.CloseHandle(handle)


@pytest.mark.skipif(os.name!='nt',reason='Native Windows job ownership')
def test_windows_job_assignment_failure_never_launches_inference(tmp_path,monkeypatch):
    from pansegai.inference.windows_job import WindowsWorkerJob
    marker=tmp_path/'worker-started'
    def refuse(self,pid):raise OSError('Synthetic assignment refusal')
    monkeypatch.setattr(WindowsWorkerJob,'assign',refuse)
    with pytest.raises(OSError,match='assignment refusal'):
        RunCancellation().run([sys.executable,'-c',"import pathlib; pathlib.Path("+repr(str(marker))+").write_text('bad')"],env=os.environ.copy())
    assert not marker.exists()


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
