"""Logged ready terminal. Delegate every argument to the installed console CLI."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys

from windows_client import ROOT, Session, adapter_snapshot


def child_environment(root=ROOT):
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PANSEGAI_ROUTES_CONFIG', 'PANSEGAI_OFFLINE'):
        env.pop(name, None)
    env['PATH'] = os.pathsep.join([str(root/'windows-bin'), str(root/'.venv-client/Scripts'),
                                   str(Path(sys.executable).parent), env.get('PATH', '')])
    env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PROMPT='PanSegAI $P$G')
    return env


def open_ready(root=ROOT):
    state = json.loads((root/'.pansegai-client.json').read_text(encoding='utf-8'))
    if state.get('phase') != 'READY':
        print('Setup is incomplete. Double-click START_WINDOWS.cmd while online.')
        return 2
    # Use the installed interpreter and validate its environment/source seal.
    python = root/'.venv-client/Scripts/python.exe'
    check = subprocess.run([str(python), '-c',
        'from pansegai.cli.local_setup import managed_routes; assert managed_routes() is not None'],
        cwd=root, env=child_environment(root))
    if check.returncode:
        return check.returncode
    print('\nPANSEGAI TERMINAL READY — Windows client candidate 0.3.0\n'
          'Enter each command from WINDOWS_REHEARSAL.md (or CLIENT_QUICK_START.md).\n'
          'pansegai "path-to-scan.nii.gz" --out "results\\run-01"\n'
          'Each pansegai command saves its own technical log automatically.\n'
          'Optional interactive Studio: python start.py run\n'
          'Type exit when finished. No permanent PATH changes.\n', flush=True)
    shell = Path(os.environ.get('SystemRoot', r'C:\Windows'))/'System32/cmd.exe'
    return subprocess.run([str(shell), '/D', '/K'], cwd=root, env=child_environment(root)).returncode


def output_path(tokens, root=ROOT):
    for index, token in enumerate(tokens):
        if token in ('--out', '--output-dir') and index+1 < len(tokens):
            return (root/Path(tokens[index+1])).resolve()
        if token.startswith(('--out=', '--output-dir=')):
            return (root/Path(token.split('=', 1)[1])).resolve()
    return None


def run_command(tokens, root=ROOT, session_factory=Session):
    session = session_factory(root)
    inference = bool(tokens) and (tokens[0] == 'infer' or tokens[0].lower().endswith(('.nii', '.nii.gz')))
    destination = output_path(tokens, root) if inference else None
    # Record the existing folder so opening an old report can never masquerade
    # as a fresh successful prediction after a refused overwrite.
    existed = destination.exists() if destination else False
    session.event('typed-console-command', argv=['pansegai', *tokens],
                  expected_exit='not assumed; a deliberate rejection normally returns 2',
                  inference_requested=inference, output_preexisted=existed)
    if inference:
        session.event('physical-adapters-before', **adapter_snapshot(),
                      scope='snapshot only; not continuous proof of physical offline state')
    code, _ = session.run('pansegai', [session.cli, *tokens], expected=None)
    if inference:
        session.event('physical-adapters-after', **adapter_snapshot(),
                      scope='snapshot only; not continuous proof of physical offline state')
    receipt = None
    if destination and not existed and (destination/'run-receipt.json').is_file():
        receipt = json.loads((destination/'run-receipt.json').read_text(encoding='utf-8'))
    session.event('console-result', exit_code=code, output=str(destination) if destination else None,
                  receipt=receipt, scope='Exit 2 can be an expected input refusal; inspect the log.')
    session.support()
    if code == 0 and receipt and receipt.get('status') == 'SUCCESS':
        reports = sorted(destination.glob('*_report/index.html'))
        if reports:
            print('Opening the report from this completed inference:', reports[0], flush=True)
            try:
                os.startfile(str(reports[0]))
                session.event('report-open-requested', path=str(reports[0]),
                              visual_review='UNTESTED until observed; opening is not validation')
            except OSError as exc:
                session.event('report-open-failed', error=str(exc))
            session.support()
    return 127 if code is None else code


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ['terminal']:
        return open_ready()
    if args and args[0] == 'command':
        return run_command(args[1:])
    print('Use START_WINDOWS.cmd for setup, or READY_TERMINAL.cmd afterward.')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
