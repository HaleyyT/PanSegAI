#!/usr/bin/env python3
"""PanSegAI — review CLI (no-install shortcut).

Same as running `pansegai review`; the flow itself lives in
../../src/pansegai/cli/review.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))  # works whether or not pansegai is pip-installed

from pansegai.cli import review  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(review.run())
