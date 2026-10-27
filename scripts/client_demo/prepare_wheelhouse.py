"""Prepare an offline installer on the same OS, architecture and Python as the client."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if sys.version_info[:2]!=(3,11):p.error('Use Python 3.11.')
    if a.out.exists():p.error('Use a new wheelhouse directory.')
    a.out.mkdir(parents=True)
    args=[sys.executable,'-m','pip','wheel','--wheel-dir',str(a.out.resolve()),'-r',str(Path(__file__).resolve().parents[2]/'requirements/client-cpu.txt')]
    if os.name=='nt' or sys.platform.startswith('linux'):args+=['--extra-index-url','https://download.pytorch.org/whl/cpu']
    subprocess.run(args,check=True)
    wheels={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.out.glob('*.whl')}
    (a.out/'wheelhouse.json').write_text(json.dumps({'python':sys.version,'platform':platform.platform(),'machine':platform.machine(),'files':wheels},indent=2)+'\n')
    print(f'Offline dependency wheels prepared: {len(wheels)}. This wheelhouse is platform-specific.')


if __name__=='__main__':main()
