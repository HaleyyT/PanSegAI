"""Branded Terminal Studio command session over the sealed installed CLI."""
from __future__ import annotations
import ctypes
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import monotonic

from rich import box
from rich.live import Live
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from windows_client import ROOT, Session, adapter_snapshot


def parse_line(line):
    """Windows argv parsing without CMD, expansion, pipelines or shell execution."""
    if not line.strip():return []
    if '\x00' in line or '\n' in line or '\r' in line:
        raise ValueError('Enter one command on one line.')
    if os.name=='nt':
        shell=ctypes.WinDLL('shell32',use_last_error=True)
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        shell.CommandLineToArgvW.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_int)]
        shell.CommandLineToArgvW.restype=ctypes.POINTER(ctypes.c_wchar_p)
        kernel.LocalFree.argtypes=[ctypes.c_void_p]
        kernel.LocalFree.restype=ctypes.c_void_p
        count=ctypes.c_int()
        argv=shell.CommandLineToArgvW('studio '+line,ctypes.byref(count))
        if not argv:raise OSError(ctypes.get_last_error(),'Could not read command')
        try:return [argv[i] for i in range(1,count.value)]
        finally:kernel.LocalFree(argv)
    return shlex.split(line)


def safe_adapters():
    try:return adapter_snapshot()
    except (OSError,subprocess.SubprocessError) as exc:
        return {'confirmed_disconnected':False,'error':str(exc),'adapters':[]}


class RunDisplay:
    names=['Validate scan + model','Run sealed CPU inference','Measure + build evidence','Verify + save result']
    def __init__(self,path):
        self.path=path;self.started=monotonic();self.code=None
    def state(self):
        state={}
        for line in self.path.read_text(encoding='utf-8').splitlines() if self.path.is_file() else []:
            try:e=json.loads(line)
            except ValueError:continue
            if e.get('stage') in (1,2,3,4) and e.get('status') in {'start','complete'}:
                state[e['stage']]=e['status']
        return state
    def __rich__(self):
        state=self.state();rows=Table.grid(padding=(0,2),expand=True)
        rows.add_column(width=2);rows.add_column(ratio=1);rows.add_column(justify='right')
        for number,name in enumerate(self.names,1):
            status=state.get(number,'waiting')
            if status=='complete':symbol,label,style='✓','done','good'
            elif status=='start' and self.code is None:symbol,label,style=Spinner('dots',style='accent'),'running','accent'
            elif status=='start':symbol,label,style='■','stopped','warn'
            else:symbol,label,style='·','waiting','muted'
            rows.add_row(Text(symbol,style=style) if isinstance(symbol,str) else symbol,Text(name,style=style),Text(label,style=style))
        rows.add_row('','Elapsed',Text(f'{monotonic()-self.started:.0f} s',style='violet'))
        return Panel(rows,title='RUN / LIVE STATUS',border_style='accent',style='on #0b1020',width=86,padding=(1,2))


class Studio:
    def __init__(self,root=ROOT,session_factory=Session,console=None):
        self.root=Path(root);self.session_factory=session_factory
        from pansegai.cli import studio
        self.presentation=studio
        self.console=console or studio.console_for()
        self.last_output=None
        self.execution_blocked=False

    def heading(self):
        self.console.print(self.presentation.banner('CT fold 0 / MRI T2 fold 1 · CPU · single checkpoints'))
        self.console.print('Windows client edition 0.5.0',style='violet')
        self.console.print('Type a pansegai command here. Paste quoted scan paths. help lists actions. exit closes Studio.',style='muted')
        self.console.print('Instructions: START_HERE.html · Technical logs are saved automatically.\n',style='muted')

    def help(self):
        table=Table(box=box.SIMPLE,show_header=True,header_style='accent')
        table.add_column('Command');table.add_column('Action')
        for command,meaning in [
            ('pansegai "scan.nii.gz" --out "results/run-01"','Fresh inference with acquisition metadata beside the scan'),
            ('pansegai \"scan.nii.gz\" --out \"results/comparator-01\" --model totalsegmentator','Fresh pinned TotalSegmentator CPU comparator'),
            ('test','Software tests, coverage, browser controls and model preflight; no trained inference'),
            ('coverage','Open the latest saved software coverage report'),
            ('replay','Re-score 100 original MRI development-validation saved masks; no new inference'),
            ('open latest','Open the last successful result; no new inference'),
            ('guide','Open the same client START_HERE.html'),
            ('cls / clear','Clear the screen; saved logs and results are retained'),
            ('exit','Close this Studio session')]:table.add_row(command,meaning)
        self.console.print(table)

    def opened(self,path):
        if not path.is_file():raise ValueError('No saved report is available at '+str(path))
        os.startfile(str(path.resolve()))
        self.console.print('Opened saved report: '+str(path),style='muted')

    def execute(self,tokens):
        if not tokens:return True
        verb=tokens[0].lower()
        if len(tokens)==1 and verb in {'cls','clear'}:
            self.console.clear()
            self.heading()
            return True
        if tokens in (['exit'],['quit']):return False
        if tokens==['help']:self.help();return True
        if tokens==['guide']:self.opened(self.root/'START_HERE.html');return True
        if tokens==['coverage']:
            reports=list(self.root.glob('client-logs/*/qa/coverage/index.html'))
            if not reports:raise ValueError('Run test first; no saved coverage report yet.')
            self.opened(max(reports,key=lambda p:(p.stat().st_mtime_ns,str(p))));return True
        if tokens==['open','latest']:
            if self.last_output is None:raise ValueError('No successful fresh inference in this session yet.')
            reports=list(self.last_output.glob('*_report/index.html'))
            if not reports:raise ValueError('The saved result report is missing.')
            self.opened(reports[0]);return True
        if self.execution_blocked:
            raise ValueError("Execution stopped after an interrupted run. Keep the logs and confirm its process has ended before reopening Studio.")
        session=self.session_factory(self.root)
        if verb=='pansegai':
            args=tokens[1:];command=[session.cli,*args]
        elif tokens==['test']:
            args=[];command=[sys.executable,self.root/'run_tests.py','--assets-dir',self.root/'assets/client-assets-20261028.1','--mutations','--out',session.folder/'qa']
        elif tokens==['replay']:
            args=[];command=[sys.executable,self.root/'scripts/client_demo/replay_validation.py','--handover',self.root/'assets/client-assets-20261028.1/handover','--out',session.folder/'validation-row']
        else:
            raise ValueError('Use a pansegai command, help, test, coverage, replay, guide, cls, clear, open latest or exit. Windows shell commands are not executed here.')
        inference=bool(args) and (args[0]=='infer' or args[0].lower().endswith(('.nii','.nii.gz')))
        destination=None
        for index,t in enumerate(args):
            if t=='--out' and index+1<len(args):destination=(self.root/args[index+1]).resolve()
            elif t.startswith('--out='):destination=(self.root/t.split('=',1)[1]).resolve()
        existed=destination.exists() if destination else False
        session.event('studio-command',argv=tokens,inference_requested=inference,output_preexisted=existed)
        input_token = args[args.index('--input')+1] if inference and args[0]=='infer' and '--input' in args and args.index('--input')+1<len(args) else args[0] if inference else None
        inspect_adapters = inference and input_token is not None and (self.root/input_token).is_file()
        if inspect_adapters:
            self.console.print('Preparing run · checking local adapter status…',style='muted')
            session.event('physical-adapters-before',**safe_adapters(),scope='Snapshot, not continuous physical-offline proof')
        progress=session.folder/'progress.jsonl'
        display=RunDisplay(progress)
        # Stage events come from actual child-engine boundaries. Never infer a
        # completed stage from a timer, spinner, log substring or exit alone.
        if inference:
            with Live(display,console=self.console,refresh_per_second=4,transient=False):
                code,_=session.run('pansegai',command,expected=None,extra_env={'PANSEGAI_PROGRESS_FILE':str(progress)})
                display.code=code
        else:
            code,_=session.run(verb,command,expected=None)
        if getattr(session, 'blocked', False):
            self.execution_blocked=True
        if inspect_adapters:
            session.event('physical-adapters-after',**safe_adapters(),scope='Snapshot, not continuous physical-offline proof')
        receipt=None
        if destination and not existed and (destination/'run-receipt.json').is_file():
            receipt=json.loads((destination/'run-receipt.json').read_text(encoding='utf-8'))
        success=inference and code==0 and receipt and receipt.get('status')=='SUCCESS'
        session.event('studio-result',exit_code=code,receipt=receipt,output=str(destination) if destination else None,
                      fresh_verified_success=bool(success),visual_review='UNTESTED')
        if success:
            self.last_output=destination
            name=receipt['case_id']
            metadata_path=destination/(name+'_pancreas.json')
            metadata=json.loads(metadata_path.read_text())
            from pansegai.cli.client_studio import show_result
            show_result(metadata,destination/(name+'_report'),receipt)
            try:
                self.opened(destination/(name+'_report/index.html'))
            except OSError as exc:
                session.event('report-open-failed',error=str(exc),visual_review='UNTESTED')
                self.console.print('Result saved; open its report manually: '+str(destination/(name+'_report/index.html')),style='warn')
        elif inference:
            self.console.print(Panel('No successful prediction was accepted. Exit '+str(code)+'.\nThe diagnostic above and technical logs are preserved. Correct the input before trying again.',title='INPUT / RUN STOPPED',border_style='warn'))
        else:self.console.print('Command finished with exit '+str(code)+'. Saved scoring, tests and report display are separate from inference.',style='muted')
        session.support()
        return True

    def loop(self):
        self.heading()
        while True:
            try:
                line=self.console.input('[bold #5de4df]PanSegAI › [/bold #5de4df]')
                if not self.execute(parse_line(line)):return 0
            except EOFError:return 0
            except KeyboardInterrupt:self.console.print('\nCommand interrupted. Type exit to close Studio.',style='warn')
            except (OSError,ValueError,KeyError,TypeError) as exc:self.console.print(Text('Could not continue: '+str(exc),style='warn'))


def main():
    # A source preview cannot masquerade as a successfully installed client.
    from pansegai.cli.local_setup import managed_routes
    route=managed_routes()
    if route is None or Path(sys.prefix).resolve().parent != ROOT.resolve():
        print('Use SETUP.cmd first; no owned client environment is active.',file=sys.stderr)
        return 2
    os.chdir(ROOT)
    return Studio().loop()


if __name__=='__main__':raise SystemExit(main())
