#!/usr/bin/env python3
"""Install either CPU or NVIDIA CUDA dependencies without changing the other profile."""
import argparse
import platform
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runtime', choices=['cpu', 'cuda'], help='Choose dependency profile; CUDA also supports CPU execution.')
args = parser.parse_args()
root = Path(__file__).resolve().parent
if sys.version_info[:2] != (3, 11):
    parser.error('Use Python 3.11 for this demo: python3.11 setup_demo.py')
if not args.runtime:
    args.runtime = input('Install CPU or NVIDIA GPU support? [cpu/cuda, default cpu]: ').strip().lower() or 'cpu'
if args.runtime not in {'cpu', 'cuda'}:
    parser.error('Choose cpu or cuda.')
if platform.system() not in {'Linux', 'Darwin'}:
    parser.error('This installer supports Linux and macOS; native Windows has not been validated.')
if args.runtime == 'cuda' and platform.system() != 'Linux':
    parser.error('CUDA profile requires a compatible Linux NVIDIA machine. Use cpu on macOS; native PyTorch may also expose MPS.')
env = root / ('.venv-' + args.runtime)
python = env / 'bin/python'
wheel = root / 'packages/pansegai-0.3.0-py3-none-any.whl'
if not wheel.is_file():
    parser.error('Extract the full demo kit before running setup; packages/wheel is missing.')
def run(*command):
    subprocess.run([str(x) for x in command], check=True)
try:
    if not python.exists():
        run(sys.executable, '-m', 'venv', env)
    run(python, '-m', 'pip', 'install', '--upgrade', 'pip')
    torch = [python, '-m', 'pip', 'install', 'torch==2.13.0', 'torchvision==0.28.0']
    if platform.system() == 'Linux':
        torch += ['--index-url', 'https://download.pytorch.org/whl/' + ('cpu' if args.runtime == 'cpu' else 'cu130')]
    run(*torch)
    run(python, '-m', 'pip', 'install', str(wheel) + '[nnunet,web]', 'torch==2.13.0', 'torchvision==0.28.0')
    run(python, '-m', 'pip', 'check')
    run(env / 'bin/pansegai', 'doctor', '--config', root / 'pansegai.json', '--device', 'cpu' if args.runtime == 'cpu' else 'cuda')
except subprocess.CalledProcessError as exc:
    sys.exit(exc.returncode)
print('Ready. Launch: python3 run_demo.py --environment ' + args.runtime + ' --interactive')
