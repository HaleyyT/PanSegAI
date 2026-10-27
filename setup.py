"""Include the same browser assets in wheels as in source checkouts."""
from pathlib import Path
import shutil
from setuptools import setup
from setuptools.command.build_py import build_py

class BuildWithStudio(build_py):
    def run(self):
        super().run()
        root = Path(__file__).parent
        destination = Path(self.build_lib) / 'pansegai' / 'web' / 'static'
        destination.mkdir(parents=True, exist_ok=True)
        for name in ('live.html', 'live.css', 'live.js', 'surface.js', 'surface.css', 'surface-panel.html', 'report.js', 'report.css', 'report-panel.html'):
            shutil.copy2(root / 'prototype' / name, destination / name)
        shutil.copytree(root / 'prototype' / 'assets', destination / 'assets', dirs_exist_ok=True)

setup(cmdclass={'build_py': BuildWithStudio})
