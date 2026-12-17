"""Terminal presentation only: the inference engine and evidence remain unchanged."""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter

import questionary
from prompt_toolkit.output import ColorDepth
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

THEME = Theme({'accent':'#5de4df','violet':'#bb9af7','muted':'#a5b4cd','ink':'#eef2ff','good':'#a6e3a1','warn':'#f9c97b'})
BACKGROUND = 'on #0b1020'


def console_for(file=None, no_color=False, **kwargs):
    return Console(file=file or sys.stderr, theme=THEME, no_color=no_color or 'NO_COLOR' in os.environ,
                   highlight=False, **kwargs)


def banner(model_label="Legacy CT · Fold 02"):
    from pansegai import __version__
    mascot = Text()
    for line, style in [
        ('    ╭────╮   ╭───────╮\n', 'accent'),
        ('  ╭─╯ ◉  ╰───╯  ◉    ╰╮\n', 'accent'),
        ('  ╰╮       ◡         ╭╯\n', 'violet'),
        ('   ╰──────╮   ╭──────╯\n', 'violet'),
        ('          ╰───╯', 'violet'),
    ]:
        mascot.append(line, style)
    grid = Table.grid(padding=(0, 3), expand=True)
    grid.add_column(no_wrap=True)
    grid.add_column(ratio=1)
    grid.add_row(mascot, Text.assemble(('P A N S E G A I\n','bold #5de4df'),
        (f'TERMINAL STUDIO  /  {__version__}\n\n','muted'),
        ('A little curiosity.\nA whole new perspective.','bold #eef2ff')))
    return Panel(Group(grid, Text(f'\nWhole-pancreas segmentation  ·  {model_label}  ·  Research use only',style='muted')),
                 border_style='accent',style=BACKGROUND,padding=(1,2),title='[violet]✦  PIP / YOUR IMAGING COMPANION[/violet]',width=86)


class Terminal:
    def __init__(self, no_color=False):
        self.console = console_for(no_color=no_color)
        self.rich = self.console.is_terminal and os.environ.get('TERM') != 'dumb'

    def line(self, text):
        self.console.print(Text(text,style='muted'))

    def heading(self):
        if self.rich:
            self.console.print(banner())
            self.console.print('  ↑ ↓ choose   enter select   tab complete paths   ctrl+c cancel\n',style='muted')
        else:
            from pansegai import __version__
            self.line(f'PANSEGAI / TERMINAL STUDIO {__version__} | Legacy CT · Fold 2')

    @contextmanager
    def stage(self, number, label):
        started = perf_counter()
        terminal = self
        spinner = Spinner('dots', style='accent')
        names = ['Validate scan + model', 'Let the model have a look', 'Measure + build evidence', 'Save your result']
        class Display:
            def __rich__(self):
                rows = Table.grid(padding=(0,2),expand=True)
                rows.add_column(width=2); rows.add_column(ratio=1); rows.add_column(justify='right')
                for i, name in enumerate(names,1):
                    if i < number:
                        rows.add_row(Text('✓',style='good'),Text(name,style='muted'),Text('done',style='good'))
                    elif i == number:
                        rows.add_row(spinner,Text(name,style='bold #5de4df'),Text(f'{perf_counter()-started:.0f}s',style='violet'))
                    else:
                        rows.add_row(Text('·',style='muted'),Text(name,style='muted'),Text('waiting',style='muted'))
                return Panel(Group(rows,Text('\nActual stage time · no estimated percentage · Ctrl+C cancels',style='muted')),
                             title=f'[violet]RUN / {number:02d} OF 04[/violet]',border_style='accent',style=BACKGROUND,padding=(1,2),width=86)
        if not self.rich:
            self.line(f'[{number}/4] {label}')
        try:
            if self.rich:
                with Live(Display(),console=self.console,refresh_per_second=6,transient=True):
                    yield
            else:
                yield
        except BaseException:
            self.console.print(Text(f'  ■ {label} stopped · {perf_counter()-started:.1f}s',style='warn'))
            raise
        else:
            self.console.print(Text(f'  ✓ {label} · {perf_counter()-started:.1f}s',style='good'))


def _answer(question):
    value = question.unsafe_ask()
    if value is None:
        raise KeyboardInterrupt
    return value


def clean_path(value):
    # Finder/terminal drag-and-drop commonly surrounds a path with quotes.
    value = value.strip()
    if len(value)>1 and value[0]==value[-1] and value[0] in {'\"', "'"}:
        value=value[1:-1]
    return Path(value).expanduser()


def interactive(args):
    if not sys.stdin.isatty():
        raise ValueError('--interactive requires a terminal; provide flags for scripts.')
    c=console_for(no_color=args.no_color)
    style=questionary.Style([] if args.no_color or 'NO_COLOR' in os.environ else [
        ('qmark','fg:#5de4df bold'),('question','bold'),('answer','fg:#bb9af7 bold'),
        ('pointer','fg:#5de4df bold'),('highlighted','fg:#5de4df bold'),
        ('selected','fg:#bb9af7'),('instruction','fg:#8995ad'),('text',''),
    ])
    opts={'style':style,'qmark':'◆'}
    if args.no_color or 'NO_COLOR' in os.environ:
        opts['color_depth']=ColorDepth.DEPTH_1_BIT
    def choose(label, choices, default=None):
        return _answer(questionary.select(label,choices=[questionary.Choice(title,value=value) for title,value in choices],
                                          default=default,pointer='›',**opts))
    def section(name):
        c.print(); c.rule(Text(name,style='violet'),style='violet'); c.print()
    root=args.config.expanduser().resolve().parent if args.config else Path.cwd()
    bundled=root/'demo/image/pancreas_004.nii.gz'
    bundled_ref=root/'demo/reference/pancreas_004.nii.gz'
    section('01 / BRING A SCAN')
    use_demo=False
    if args.input is None and bundled.is_file():
        use_demo=choose('Where shall we begin?',[
            ('Run the bundled demo · verified fold-2 case','demo'),
            ('Choose my own CT volume','custom')],'demo')=='demo'
    if use_demo:
        args.input=bundled
        args.case_id='pancreas_004'
        args.mode='verified'
        c.print(Text('  pancreas_004 · original CT included in this kit',style='accent'))
    else:
        def nifti_path(value):
            p=clean_path(value)
            return True if p.is_file() and (p.name.lower().endswith('.nii') or p.name.lower().endswith('.nii.gz')) else 'Choose an existing .nii or .nii.gz CT file.'
        args.input=clean_path(_answer(questionary.path('CT volume',default=str(args.input or ''),validate=nifti_path,**opts)))
        args.case_id=_answer(questionary.text('Case label',default=args.case_id or 'scan',**opts))
        args.mode=choose('Input identity',[
            ('General CT · unseen status is not assumed','general'),
            ('Verified evaluation · exact frozen source required','verified')],args.mode)
    reference_choices=[]
    if use_demo and bundled_ref.is_file():
        reference_choices.append(('Use the bundled reference · show comparison scores','bundled'))
    reference_choices += [('Choose a reference mask','custom'),('No reference · prediction measurements only','none')]
    reference_default='bundled' if use_demo and bundled_ref.is_file() else 'custom' if args.reference else 'none'
    ref=choose('Reference mask',reference_choices,reference_default)
    if ref=='bundled':
        args.reference=bundled_ref
    elif ref=='none':
        args.reference=None
    else:
        args.reference=clean_path(_answer(questionary.path('Reference NIfTI',default=str(args.reference or ''),
            validate=lambda v: True if clean_path(v).is_file() else 'Choose an existing reference file.',**opts)))
    section('02 / MAKE IT YOURS')
    import torch
    cuda=torch.cuda.is_available()
    mps=bool(getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())
    devices=[questionary.Choice('CPU · works without a graphics card',value='cpu'),
             questionary.Choice('NVIDIA GPU · CUDA',value='cuda',disabled=None if cuda else 'not available in this environment'),
             questionary.Choice('Apple GPU · MPS (experimental)',value='mps',disabled=None if mps else 'not available in this environment'),
             questionary.Choice('Auto · choose available hardware',value='auto')]
    available={'cpu','auto'} | ({'cuda'} if cuda else set()) | ({'mps'} if mps else set())
    default=args.device if args.device in available else 'cpu'
    if args.device not in available:
        c.print(Text(f'  Requested {args.device} is unavailable. Choose an available device below.',style='warn'))
    args.device=_answer(questionary.select('Execution device',choices=devices,default=default,pointer='›',**opts))
    args.tta=choose('Inference setting',[
        ('Faster · mirrored augmentation off','off'),('Full augmentation · slower, prediction may differ','on')],args.tta)
    c.print('  Faster mode changes the prediction; accuracy can differ.',style='muted')
    default_output=str(args.output_dir or Path('results')/(args.case_id+'-'+datetime.now().strftime('%Y%m%d-%H%M%S')))
    args.output_dir=clean_path(_answer(questionary.path('Save this run to',default=default_output,
        validate=lambda v: True if v.strip() and not clean_path(v).exists() else 'Choose a new folder; existing results are preserved.',**opts)))
    section('03 / READY WHEN YOU ARE')
    table=Table.grid(padding=(0,2),expand=True)
    table.add_column(style='muted'); table.add_column(style='ink',ratio=1)
    for key,value in [('Scan',str(args.input)),('Reference',str(args.reference) if args.reference else 'None · comparisons not evaluated'),
                      ('Case / identity',f'{args.case_id} / {args.mode}'),('Device',args.device.upper()),
                      ('Augmentation',args.tta),('Output',str(args.output_dir))]:
        table.add_row(Text(key),Text(value))
    c.print(Panel(table,title='[accent]YOUR RUN[/accent]',border_style='violet',style=BACKGROUND,padding=(1,2),width=86))
    c.print('  Whole pancreas including tumour · final source/model validation runs next.\n',style='muted')
    if not _answer(questionary.confirm('Start segmentation?',default=True,**opts)):
        raise KeyboardInterrupt
    c.print()


def result_panel(data):
    table=Table(show_header=False,box=box.SIMPLE,padding=(0,2),expand=True)
    table.add_column(style='muted'); table.add_column(justify='right',style='bold #eef2ff')
    for name,key,unit in [('Predicted volume','prediction_volume_ml','mL'),('Foreground voxels','predicted_foreground_voxels',''),
                          ('Connected components','predicted_component_count',''),('Dice','dice',''),('HD95','hd95_mm','mm'),
                          ('Precision','precision',''),('Recall','recall',''),('IoU','iou','')]:
        value=data['metrics'].get(key)
        label=(f'{value:.4f} {unit}'.strip() if isinstance(value,float) else str(value)) if value is not None else 'Not evaluated'
        table.add_row(Text(name),Text(label,style='muted' if value is None else 'bold #5de4df'))
    status='SAVED RESULT · no new inference' if data.get('result_kind')=='saved' else 'SEGMENTATION COMPLETE'
    details=Text(f"{data['case_id']}  ·  {data['device'].upper()}  ·  TTA {data['tta']}  ·  {data['runtime_seconds']:.1f}s\n",style='violet')
    details.append(data['upload_context']['training_exposure'],style='muted')
    paths=Text('\nOpen the evidence report\n',style='bold #eef2ff')
    paths.append(str(Path(data['output_dir'])/'report/index.html'),style='accent')
    paths.append('\n\nMask + metrics + provenance\n',style='bold #eef2ff')
    paths.append(str(data['output_dir']),style='muted')
    return Panel(Group(details,table,paths),title=Text('✦ '+status,style='good'),border_style='accent',style=BACKGROUND,padding=(1,2),width=86)
