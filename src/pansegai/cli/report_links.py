"""Portable report locations with terminal hyperlinks and visible file URIs."""
from pathlib import Path
from rich.console import Console
from rich.style import Style
from rich.text import Text


def print_review_links(directory: Path, *, console: Console | None = None) -> None:
    console = console or Console()
    for label, name in [('Combined slice / 3D / metrics report', 'index.html'),
                        ('Original static overlays', 'static-overlays.html')]:
        path = directory.expanduser().resolve() / name
        if path.is_file():
            uri = path.as_uri()
            console.print(Text.assemble(label + ': ', (uri, Style(link=uri))), soft_wrap=True)
