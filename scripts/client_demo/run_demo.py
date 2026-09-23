#!/usr/bin/env python3
"""Launch the shared PanSegAI CLI using either installed dependency profile."""
import argparse
import os
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__, add_help=False)
parser.add_argument('--environment', choices=['cpu', 'cuda'], default='cpu')
args, remaining = parser.parse_known_args()
if not remaining:
    remaining = ['--interactive']
root = Path(__file__).resolve().parent
cli = root / ('.venv-' + args.environment) / 'bin/pansegai'
if not cli.exists():
    parser.error('Install this profile first: python3.11 setup_demo.py --runtime ' + args.environment)
# A CUDA environment can run either device. Explicit --device always wins.
if not any(x == '--device' or x.startswith('--device=') for x in remaining):
    remaining += ['--device', 'cpu' if args.environment == 'cpu' else 'cuda']
os.execv(str(cli), [str(cli), 'demo', '--config', str(root / 'pansegai.json')] + remaining)
