"""Portable filesystem fixtures without requiring Windows elevation."""
import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def make_directory_alias(tmp_path):
    aliases = []

    def create(link: Path, target: Path) -> Path:
        link, target = Path(link), Path(target).resolve()
        root = tmp_path.resolve()
        if not link.parent.resolve().is_relative_to(root) or not target.is_relative_to(root):
            raise ValueError('Test aliases must stay within this test temporary directory.')
        junction = False
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            if os.name != 'nt' or getattr(exc, 'winerror', None) != 1314:
                raise
            subprocess.run([os.environ.get('COMSPEC', r'C:\Windows\System32\cmd.exe'),
                            '/d', '/c', 'mklink', '/J', str(link), str(target)],
                           check=True, capture_output=True, text=True)
            junction = True
        aliases.append((link, junction))
        assert link.resolve() == target
        return link

    yield create

    # Remove only these aliases, never recurse into their targets.
    for link, junction in reversed(aliases):
        if junction:
            link.rmdir()
        else:
            link.unlink()
