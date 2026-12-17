"""Small synchronous Windows client front end; inference stays in the sealed CLI."""
from __future__ import annotations

import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'assets/client-assets-20261028.1'
VERSION = '0.5.0'


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def clean_path(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    if not value or '\x00' in value:
        raise ValueError('Paste a file path, or press Enter at the menu to return.')
    return Path(value).expanduser().resolve()


def memory_snapshot():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                    *[(name, ctypes.c_ulonglong) for name in
                      ['total', 'available', 'page_total', 'page_available', 'virtual_total', 'virtual_available', 'extended']]]
    if os.name != 'nt':
        return {'available_bytes': None, 'load_percent': None}
    value = Memory()
    value.length = ctypes.sizeof(value)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        return {'available_bytes': None, 'load_percent': None}
    return {'available_bytes': value.available, 'load_percent': value.load}


def adapter_snapshot():
    """No network request: inspect Windows physical adapter status locally."""
    ps = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    result = subprocess.run([str(ps), '-NoProfile', '-NonInteractive', '-Command',
        '$ErrorActionPreference="Stop"; @(Get-NetAdapter -Physical | Select-Object Name,Status,InterfaceDescription) | ConvertTo-Json -Compress'],
        capture_output=True, text=True, timeout=25, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        return {'confirmed_disconnected': False, 'error': result.stderr.strip(), 'adapters': []}
    try:
        items = json.loads(result.stdout) if result.stdout.strip() else []
        items = items if isinstance(items, list) else [items]
        disconnected = bool(items) and all(x.get('Status') in {'Disconnected', 'Disabled', 'Not Present'} for x in items)
        return {'confirmed_disconnected': disconnected, 'adapters': items}
    except (ValueError, TypeError):
        return {'confirmed_disconnected': False, 'error': 'Unrecognized adapter result', 'adapters': []}


class Session:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.folder = self.root / 'client-logs' / (stamp() + '-' + uuid.uuid4().hex[:6])
        self.folder.mkdir(parents=True, exist_ok=False)
        self.events = self.folder / 'events.jsonl'
        self.last_report = None
        self.active_pid = None
        self.blocked = False
        self.event('session', version=VERSION, root=str(self.root), user=os.environ.get('USERNAME'),
                   python=sys.executable, platform=sys.platform, memory=memory_snapshot(),
                   scope='Candidate frontend; fresh inference, saved display and rehearsal remain distinct')

    def event(self, kind, **data):
        with self.events.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'kind': kind, **data}) + '\n')

    def say(self, text):
        print(text, flush=True)
        with (self.folder / 'session.txt').open('a', encoding='utf-8') as stream:
            stream.write(str(text) + '\n')

    def offline(self):
        snapshot = adapter_snapshot()
        self.event('physical-adapters', **snapshot)
        if not snapshot['confirmed_disconnected']:
            self.say('Turn Wi-Fi OFF and unplug Ethernet, then choose this action again. No inference started.\n'
                     'If Windows cannot report adapter state, this offline rehearsal cannot be verified.')
            return False
        self.say('Windows reports physical adapters disconnected/disabled. Keep them off through report review.')
        return True

    def run(self, label, args, *, expected=0, extra_env=None):
        """Tee noninteractive child output and sample RAM without operator paperwork."""
        if self.blocked:
            self.say('Further execution stopped after an unresolved interruption. Keep logs and return for review.')
            return None, ''
        log = self.folder / (stamp() + '-' + label + '.log')
        resource = self.folder / (log.stem + '-memory.csv')
        done = threading.Event()
        self.say('\n' + label + '\nLogs are saved automatically. ' + str(log))
        self.event('command-start', label=label, argv=list(map(str, args)), log=log.name, expected_exit=expected)
        def sample():
            with resource.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=['utc', 'available_bytes', 'load_percent'])
                writer.writeheader()
                while True:
                    writer.writerow({'utc': datetime.now(timezone.utc).isoformat(), **memory_snapshot()})
                    stream.flush()
                    if done.wait(5):
                        return
        thread = threading.Thread(target=sample, daemon=True)
        process = None
        started = time.monotonic()
        interrupted = False
        env = os.environ.copy()
        for key in ['PYTHONPATH', 'PANSEGAI_OFFLINE', 'PANSEGAI_ROUTES_CONFIG', 'PANSEGAI_PROGRESS_FILE']:
            env.pop(key, None)
        env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        env.update(extra_env or {})
        try:
            if os.name == 'nt':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            thread.start()
            with log.open('x', encoding='utf-8') as stream:
                process = subprocess.Popen(list(map(str, args)), cwd=self.root, env=env,
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf-8', errors='replace', bufsize=1,
                    creationflags=getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0))
                self.active_pid = process.pid
                self.event('owned-process', label=label, pid=process.pid)
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        stream.write(line)
                        stream.flush()
                    code = process.wait()
                except KeyboardInterrupt:
                    interrupted = True
                    # An interrupted process tree needs review before another run.
                    self.blocked = True
                    self.event('operator-interruption', label=label, pid=process.pid)
                    # Do not report graceful cancellation/receipt/PID coverage from this cleanup.
                    if process.poll() is None:
                        if os.name == 'nt':
                            cleanup = subprocess.run([str(Path(os.environ['SystemRoot']) / 'System32/taskkill.exe'),
                                '/PID', str(process.pid), '/T', '/F'], capture_output=True, text=True)
                            self.event('owned-tree-forced-cleanup', pid=process.pid, exit_code=cleanup.returncode,
                                       output=cleanup.stdout, error=cleanup.stderr)
                        else:
                            process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        self.blocked = True
                    code = 130
        except (OSError, ValueError) as exc:
            self.say('Could not run: ' + str(exc))
            code = 127
        finally:
            done.set()
            thread.join(timeout=6)
            self.active_pid = None
            if os.name == 'nt':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        text = log.read_text(encoding='utf-8') if log.is_file() else ''
        self.event('command-end', label=label, exit_code=code, expected_exit=expected,
                   elapsed_seconds=round(time.monotonic()-started, 3), interrupted=interrupted,
                   status=('RETURNED' if expected is None else 'PASS' if code == expected else 'FAIL') if not interrupted else 'FAIL',
                   memory_samples=resource.name, peak_memory='not measured; available RAM sampled every 5s')
        if interrupted:
            self.say('Interrupted; failure retained. Cleanup is not a graceful Ctrl+C acceptance pass.')
        return code, text

    @property
    def cli(self):
        return self.root / '.venv-client' / ('Scripts/pansegai.exe' if os.name == 'nt' else 'bin/pansegai')

    def new_output(self, label):
        return self.root / 'results' / (label + '-' + stamp() + '-' + uuid.uuid4().hex[:6])

    def reject(self):
        image = ASSETS / 'demo_mri_replay/scan.nii.gz'
        destination = self.new_output('rejected-unknown')
        missing = self.folder / 'intentionally-missing-acquisition.json'
        code, text = self.run('expected-rejection', [self.cli, image, '--out', destination, '--input-metadata', missing], expected=2)
        passed = code == 2 and 'Modality is uncertain' in text and not destination.exists()
        self.event('rejection-check', status='PASS' if passed else 'FAIL', exit_code=code,
                   no_output_folder=not destination.exists(), output=str(destination))
        self.say('PASS: uncertain input refused before prediction.' if passed else 'FAIL: rejection evidence did not match the required behavior.')
        self.support()

    def infer(self, image, *, label='scan', modality=None, reference=None):
        if not image.is_file() or not image.name.lower().endswith(('.nii', '.nii.gz')):
            self.say('Choose an existing .nii or .nii.gz scan file. Nothing was started.')
            self.event('input-refusal', path=str(image), reason='missing file or unsupported extension')
            return
        # Inference is intentionally offline for this delivery's rehearsal scope.
        if not self.offline():
            return
        destination = self.new_output(label)
        command = [self.cli, image, '--out', destination]
        if modality:
            command += ['--modality', modality]
        if reference:
            command += ['--reference', reference]
        self.say('Fresh CPU inference on one sealed checkpoint. Results get a new folder automatically.\n'
                 'CT can take over 77 minutes. Keep power connected. Logs and RAM samples are automatic.')
        code, _ = self.run(label + '-fresh-inference', command)
        receipt = destination / 'run-receipt.json'
        record = json.loads(receipt.read_text()) if receipt.is_file() else None
        self.event('inference-result', output=str(destination), exit_code=code, receipt=record,
                   status='PASS' if code == 0 and record and record.get('status') == 'SUCCESS' else 'FAIL')
        reports = list(destination.glob('*_report/index.html')) if destination.is_dir() else []
        if code == 0 and record and record.get('status') == 'SUCCESS' and reports:
            self.last_report = reports[0]
            self.say('Verified inference completed. ' + str(destination))
            self.open_report(self.last_report)
        else:
            self.say('Run did not produce a verified success. Evidence retained; no result was relabelled.')
        self.support()

    def custom(self):
        value = input('Paste scan path (Copy as path is accepted; Enter returns): ').strip()
        if not value:
            return
        image = clean_path(value)
        stem = image.name[:-7] if image.name.lower().endswith('.nii.gz') else image.stem
        metadata = image.with_name(stem + '.json')
        modality = None
        if not metadata.is_file():
            self.say('No adjacent acquisition declaration. Choose only if confirmed from acquisition records:\n'
                     '1 CT   2 MRI T2   3 Uncertain / other (refuse)')
            choice = input('Choice [3]: ').strip() or '3'
            if choice not in {'1', '2'}:
                self.event('uncertain-user-input-refused', path=str(image), no_inference=True)
                self.say('Refused: acquisition type is uncertain/unsupported. No prediction started.')
                return
            modality = {'1': 'CT', '2': 'MRI_T2'}[choice]
        self.infer(image, label='client-scan', modality=modality)

    def open_report(self, path):
        self.say('Opening saved prediction/report; this does NOT run inference. Keep Wi-Fi off for offline review.')
        try:
            os.startfile(str(path.resolve()))
            self.event('report-open-requested', path=str(path), view_coverage='human confirmation pending')
            answer = input('Did the report open and its slices/3D controls work? [y/n/s=not checked]: ').strip().lower()
            self.event('human-report-observation', path=str(path), answer=answer,
                       status={'y':'OPERATOR_REPORTED_PASS','n':'OPERATOR_REPORTED_FAIL'}.get(answer,'UNTESTED'),
                       adapter_snapshot=adapter_snapshot(), scope='operator report, not automated visual/clinical validation')
        except OSError as exc:
            self.event('report-open-failed', path=str(path), error=str(exc))
            self.say('Open manually in File Explorer: ' + str(path))

    def browse(self):
        reports = sorted([*self.root.glob('results/*/*_report/index.html'),
                          *self.root.glob('handover-checks/*/mri/scan_report/index.html'),
                          *self.root.glob('handover-checks/*/ct/scan_report/index.html')],
                         key=lambda p: p.stat().st_mtime, reverse=True)[:12]
        if not reports:
            self.say('No saved reports in this fresh installation yet.')
            return
        for index, report in enumerate(reports, 1):
            self.say(f'{index}. {report.relative_to(self.root)}')
        answer = input('Report number (Enter returns): ').strip()
        if answer.isdigit() and 1 <= int(answer) <= len(reports):
            self.open_report(reports[int(answer)-1])

    def rehearsal(self):
        if not self.offline():
            return
        self.say('Full QA + saved-row replay + rejection + fresh MRI/CT. This may take several hours.\n'
                 'Do not interrupt MAIN. This is technical rehearsal, not client/clinical approval.')
        if input('Start full rehearsal? [y/N]: ').strip().lower() != 'y':
            return
        code, _ = self.run('full-offline-rehearsal', [sys.executable, self.root / 'start.py', 'acceptance', '--include-ct'])
        summaries = sorted(self.root.glob('handover-checks/*/summary.json'), key=lambda p:p.stat().st_mtime)
        if summaries:
            summary = json.loads(summaries[-1].read_text())
            self.event('main-summary', source=str(summaries[-1]), summary=summary)
            self.say('MAIN exit ' + str(code) + '; summary: ' + str(summary.get('status')))
            if code == 0:
                for name in ['mri', 'ct']:
                    report = summaries[-1].parent / name / 'scan_report/index.html'
                    if report.is_file():
                        self.open_report(report)
        self.support()

    def support(self):
        """Allowlisted technical records only; never include scans/models/viewers."""
        destination = self.folder / 'support-evidence.zip'
        temporary = self.folder / 'support-evidence.zip.tmp'
        records = {'run-receipt.json','run_registry.csv','summary.json','saved-run.json','single-case-score.json'}
        sources = set()
        for directory in [self.root/'client-logs', self.root/'bootstrap-logs']:
            if directory.is_dir():
                sources.update(p for p in directory.rglob('*') if p.is_file() and p.suffix in {'.json','.jsonl','.log','.txt','.csv'})
        for directory in [self.root/'results', self.root/'handover-checks']:
            if directory.is_dir():
                sources.update(p for p in directory.rglob('*') if p.is_file() and p.name in records)
        for name in ['WINDOWS_DELIVERY.json','.pansegai-bootstrap.json','.pansegai-client.json','bootstrap-errors.txt']:
            path = self.root/name
            if path.is_file(): sources.add(path)
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(sources):
                if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()): continue
                if path.stat().st_size > 20*1024*1024: continue
                archive.write(path, path.relative_to(self.root).as_posix())
        os.replace(temporary, destination)
        self.say('Technical evidence saved automatically: ' + str(destination))
        return destination


def setup():
    session = Session()
    # Record the pre-install result automatically; never ask the client to transcribe it.
    for attempt in sorted((ROOT/'bootstrap-logs').glob('*/python.json')):
        session.event('bootstrap-python-history', path=str(attempt), record=json.loads(attempt.read_text(encoding='utf-8-sig')))
    python = ROOT/'.venv-client'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    state_path = ROOT/'.pansegai-client.json'
    ready = False
    if state_path.is_file() and python.is_file():
        state = json.loads(state_path.read_text())
        # Validate the existing owned environment/binding in its own interpreter.
        code, _ = session.run('existing-runtime-binding', [python, '-c',
            'from pansegai.cli.local_setup import managed_routes; print(managed_routes())'])
        ready = code == 0 and state.get('phase') == 'READY'
        if not ready:
            session.say('Existing runtime changed or is incomplete. Keep its evidence; no automatic repair or inference.')
            session.support()
            return 2
    if not ready:
        code, _ = session.run('application-setup', [sys.executable, ROOT/'start.py', 'setup'])
        session.support()
        if code:
            session.say('Setup failed. Keep this folder; no inference started.')
            return code
    # Fresh process uses the installed package and its sealed managed binding.
    return subprocess.call([str(python), str(Path(__file__).with_name('client_console.py'))], cwd=ROOT)


def menu():
    session = Session()
    state = json.loads((ROOT/'.pansegai-client.json').read_text())
    if state.get('phase') != 'READY':
        session.say('Setup is incomplete. Double-click START_WINDOWS.cmd while online.')
        return 2
    while True:
        session.say('\nPANSEGAI 0.3.8 | Windows client candidate 0.3.0\n'
            'CPU | CT fold 0 / MRI T2 fold 1 | single checkpoints | research use\n'
            '1  Run a scan — paste its file path\n'
            '2  Run supplied MRI case (fresh inference)\n'
            '3  Run supplied CT case (fresh inference; slow)\n'
            '4  Demonstrate uncertain-input rejection (no inference)\n'
            '5  Full offline Windows rehearsal (QA + MRI + CT)\n'
            '6  Open a saved result (no inference)\n'
            '7  Save technical support evidence\n'
            '0  Exit')
        try:
            choice = input('Choose a number: ').strip()
            if choice == '0':
                session.support()
                return 0
            if choice == '1': session.custom()
            elif choice in {'2','3'}:
                modality = 'MRI_T2' if choice == '2' else 'CT'
                case = ASSETS/('demo_mri_replay' if choice == '2' else 'handover/validation/ct')
                session.infer(case/'scan.nii.gz', label='mri' if choice == '2' else 'ct', reference=case/'reference.nii.gz')
            elif choice == '4': session.reject()
            elif choice == '5': session.rehearsal()
            elif choice == '6': session.browse()
            elif choice == '7': session.support()
            else: session.say('Choose 0–7.')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            session.event('action-failed', error=str(exc))
            session.say('Action failed: ' + str(exc) + '\nThe error is saved; previous results are preserved.')
            session.support()
        except EOFError:
            session.event('input-closed')
            session.support()
            return 0
        except KeyboardInterrupt:
            session.say('\nReturning to the menu. No successful inference is assumed.')
            session.event('menu-interrupted')
            session.support()


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='terminal':
        from client_console import main
        raise SystemExit(main())
    raise SystemExit(setup() if len(sys.argv)>1 and sys.argv[1]=='setup' else menu())
