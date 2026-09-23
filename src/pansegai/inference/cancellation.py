"""Cooperative cancellation with process-group cleanup for local inference."""
from __future__ import annotations

import os
import signal
import subprocess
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
        # A separate session owns preprocessing/export workers as well as the
        # predictor. POSIX process groups work on Linux and native macOS.
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, env=env, start_new_session=os.name == "posix")
        try:
            while True:
                self.check()
                try:
                    stdout, stderr = process.communicate(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    pass
            self.check()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, args, stdout, stderr)
            return subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
        except BaseException:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            elif process.poll() is None:
                process.terminate()
            try:
                process.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            finally:
                # Kill surviving workers even when the parent exited first.
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                elif process.poll() is None:
                    process.kill()
                process.communicate()
            raise
