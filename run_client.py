"""Launch the CPU client workflow without activating a virtual environment."""
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    root = Path(__file__).resolve().parent
    python = root / '.venv-client' / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    if not python.is_file():
        print('CPU environment is missing. First run: ' + ('py -3.11' if sys.platform == 'win32' else 'python3.11') + ' scripts/client_demo/setup_client.py', file=sys.stderr)
        return 2
    try:
        return subprocess.run([str(python), '-m', 'pansegai.cli.client', *(sys.argv[1:] if argv is None else argv)], cwd=root).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
