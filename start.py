"""One entry point for local bundle setup, guarded inference and QA."""
from pathlib import Path
import sys

# A fresh source ZIP must work before pansegai has been installed.
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from scripts.client_demo.client_start import main

if __name__ == '__main__':
    raise SystemExit(main())
