"""Cooperative cancellation with process-group cleanup for local inference."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Event


class InferenceCancelled(RuntimeError):
    """The caller requested cancellation; no partial result may be published."""


class RunCancellation:
    def __init__(self):
        self.event = Event()

    def check(self):
        if self.event.is_set():
            raise InferenceCancelled("Inference cancelled. You can change settings or choose another scan.")

    def run(self, args, *, env):
        self.check()
        job = None
        process = None
        # File-backed capture cannot wait forever for EOF held by a grandchild.
        # Only a bounded tail is loaded into RAM for the caller's diagnostics.
        with TemporaryFile() as stdout_file, TemporaryFile() as stderr_file:
            try:
                command = args
                if os.name == 'nt':
                    from .windows_job import WindowsWorkerJob
                    job = WindowsWorkerJob()
                    # The bootstrap cannot spawn inference until assigned. EOF
                    # from a failed/dead controller exits without executing it.
                    bootstrap = ("import sys,subprocess,ctypes; "
                                 "gate=sys.stdin.buffer.read(1); "
                                 "rc=subprocess.call(sys.argv[1:],stdin=subprocess.DEVNULL) if gate==b'1' else 125; "
                                 "ctypes.windll.kernel32.ExitProcess(rc)")
                    command = [sys.executable, '-c', bootstrap, *map(os.fspath, args)]
                process = subprocess.Popen(command, stdin=subprocess.PIPE if job else subprocess.DEVNULL,
                                           stdout=stdout_file, stderr=stderr_file, env=env,
                                           start_new_session=os.name == 'posix')
                if job:
                    job.assign(process.pid)
                    self.check()
                    process.stdin.write(b'1')
                    process.stdin.close()
                while process.poll() is None:
                    self.check()
                    self.event.wait(.1)
                self.check()
            finally:
                # This also runs after a native parent crash or successful exit:
                # descendants cannot outlive this inference request.
                if job:
                    job.close()
                elif process is not None and os.name == 'posix':
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if process is not None:
                    if process.stdin is not None and not process.stdin.closed:
                        process.stdin.close()
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=3)
            stdout, stderr = (_diagnostic_tail(f) for f in (stdout_file, stderr_file))
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, args, stdout, stderr)
            return subprocess.CompletedProcess(args, process.returncode, stdout, stderr)


def _diagnostic_tail(stream, limit=1024 * 1024):
    size = stream.seek(0, os.SEEK_END)
    stream.seek(max(0, size - limit))
    text = stream.read(limit).decode('utf-8', errors='replace')
    return ('[Earlier worker diagnostics truncated]\n' if size > limit else '') + text
