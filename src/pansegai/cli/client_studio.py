"""Guided presentation over the sealed client runner; no inference implementation."""
from pathlib import Path
import os
import sys
import questionary
import builtins
from types import SimpleNamespace
from datetime import datetime, timezone
import uuid
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from pansegai.cli import studio


def collect_run(args, readiness):
    if not sys.stdin.isatty():
        raise ValueError('Terminal Studio requires an interactive terminal.')
    console = studio.console_for()
    models = readiness['models']
    label = 'CT fold %s / MRI T2 fold %s' % (models['CT']['fold'], models['MRI_T2']['fold'])
    console.print(studio.banner(label))
    console.print('Number then Enter · paste quoted paths · Ctrl+C cancel' if os.name == 'nt' else '↑ ↓ choose · Enter select · Tab complete paths · Ctrl+C cancel', style='muted')
    opts = {'qmark':'◆', 'style':questionary.Style([
        ('qmark','fg:#5de4df bold'), ('pointer','fg:#5de4df bold'),
        ('answer','fg:#bb9af7 bold'), ('highlighted','fg:#5de4df bold')])}
    def ask(q):return studio._answer(q)
    def choose(title, choices, default=None):
        if os.name == 'nt':
            def read():
                console.print(title)
                for index, (label, value) in enumerate(choices, 1):
                    console.print(f'  {index}. {label}')
                while True:
                    answer = builtins.input('Number (Enter uses default): ').strip()
                    if not answer and default is not None: return default
                    if answer.isdigit() and 1 <= int(answer) <= len(choices): return choices[int(answer)-1][1]
                    console.print('Choose a listed number.')
            return ask(SimpleNamespace(unsafe_ask=read))
        return ask(questionary.select(title, choices=[questionary.Choice(k,value=v) for k,v in choices], default=default, **opts))
    console.rule('01 / BRING A SCAN', style='violet')
    args.modality = choose('Confirmed acquisition type', [('CT · sealed single checkpoint','CT'), ('MRI T2 · sealed single checkpoint','MRI_T2'), ('Uncertain / other modality · refuse segmentation','UNKNOWN')], args.modality or 'MRI_T2')
    if args.modality == 'UNKNOWN':
        raise ValueError('Acquisition modality is uncertain or unsupported; segmentation was not started. Confirm CT or MRI T2 from acquisition records.')
    assets = args.config.expanduser().resolve().parent.parent
    demo = assets/'demo_mri_replay/scan.nii.gz' if args.modality=='MRI_T2' else assets/'handover/validation/ct/scan.nii.gz'
    reference = assets/'demo_mri_replay/reference.nii.gz' if args.modality=='MRI_T2' else assets/'handover/validation/ct/reference.nii.gz'
    bundled = False
    if args.input is None and demo.is_file():
        bundled = choose('Input', [('Use supplied demonstration case · previously rehearsed','demo'),('Choose another scan','custom')], 'demo')=='demo'
    def path(title, default=''):
        if os.name == 'nt':
            return studio.clean_path(ask(SimpleNamespace(unsafe_ask=lambda: builtins.input(f'{title} [{default}]: ').strip() or str(default))))
        return studio.clean_path(ask(questionary.path(title, default=str(default), **opts)))
    args.input = demo if bundled else path('Scan NIfTI', args.input or '')
    if not args.input.is_file():raise ValueError('Scan file does not exist.')
    ref = choose('Reference mask', [('Use matching supplied reference','bundled'),('Choose reference','custom'),('No reference · no accuracy score','none')] if bundled and reference.is_file() else [('Choose reference','custom'),('No reference · no accuracy score','none')], 'bundled' if bundled and reference.is_file() else 'custom' if args.reference else 'none')
    args.reference = reference if ref=='bundled' else path('Matching reference NIfTI', args.reference or '') if ref=='custom' else None
    if args.modality == 'CT':
        console.print('CT can take substantially longer on CPU; the previous Mac validation example took about 77 minutes. Runtime varies.',style='warn')
    console.rule('02 / REVIEW THE LOCKED RECIPE', style='violet')
    console.print('CPU · one sealed checkpoint · mirrored augmentation ON · no post-processing', style='accent')
    console.print('Acquisition type must be known; this selection does not detect modality from pixels.\nSupplied cases have been rehearsed; this is not a new held-out evaluation.', style='muted')
    default = args.out or Path(os.environ.get('DEMO_OUT','results/studio'))/(('mri' if args.modality=='MRI_T2' else 'ct')+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-'+uuid.uuid4().hex[:6])
    args.out = path('New output folder', default)
    if args.out.exists():raise ValueError('Choose a new output folder; previous results are preserved.')
    table=Table(show_header=False)
    for key,value in [('Scan',args.input),('Reference',args.reference or 'None'),('Model',label),('Selected checkpoint',models[args.modality]['checkpoint_final_sha256']),('Output',args.out)]:table.add_row(key,str(value))
    console.print(Panel(table,title='YOUR RUN',border_style='violet'))
    console.print('Fresh CPU inference follows. For the physical offline demo disconnect Wi-Fi/Ethernet first.',style='muted')
    confirmed = ask(SimpleNamespace(unsafe_ask=lambda: builtins.input('Start real segmentation? [y/N]: ').strip().lower() == 'y')) if os.name == 'nt' else ask(questionary.confirm('Start real segmentation?',default=False,**opts))
    if not confirmed:
        raise KeyboardInterrupt


def show_result(metadata, report, receipt):
    console=studio.console_for()
    table=Table(show_header=False)
    table.add_row('CPU inference / output verification','PASS')
    table.add_row('Elapsed time',f"{receipt['elapsed_seconds']:.1f} s")
    identity = receipt.get('model_identity', {})
    table.add_row('Model', identity.get('name', 'nnU-Net baseline'))
    if identity.get('id') == 'totalsegmentator':
        table.add_row('Upstream task', identity['task'])
        table.add_row('Recipe', 'Upstream components fold 0; no project fold ensemble')
        for name, digest in identity['checkpoint_hashes'].items():
            table.add_row(name, digest)
    else:
        table.add_row('Checkpoint SHA256',receipt['checkpoint_sha256'])
    metrics = {**metadata.get('prediction_measurements',{}), **metadata.get('comparison_metrics',{})}
    if not metadata.get('comparison_metrics'):
        table.add_row('Accuracy', 'Not evaluated · no reference comparison')
    for key,value in metrics.items():
        if isinstance(value,(int,float)) and not isinstance(value,bool):table.add_row(key,f'{value:.6g}')
    console.print(Panel(table,title='SEGMENTATION COMPLETE',border_style='accent'))
    for name in ['index.html','overlay_axial.png','overlay_coronal.png','overlay_sagittal.png']:
        target=(Path(report)/name).resolve()
        console.print(Text.assemble((name+': ','accent'),(target.as_uri(),f'link {target.as_uri()}')))
    console.print('Open index.html for the combined slice / 3D / metrics viewer. PNGs are generated from this run.',style='muted')
