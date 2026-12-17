"""Redraw portfolio SVGs from published cohort aggregates; no model or network."""
from pathlib import Path
import importlib.util
import json
import re

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / 'docs/results/summary.json').read_text())
    spec = importlib.util.spec_from_file_location('public_results_renderer', ROOT / 'docs/results/render_public_viewer.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    destination = ROOT / 'docs/images'
    destination.mkdir(exist_ok=True)
    for key, rows in [('delivered', data['delivered']), ('research', data['research'])]:
        for row in rows:
            assert abs(row['delta'] - (row['nnunet']['mean_dice'] - row['comparator']['mean_dice'])) < 1e-12
        svg = renderer.chart(rows, key)
        svg = re.sub(r'(<svg[^>]+>)', r'\1<rect width="100%" height="100%" fill="white"/>', svg, count=1)
        (destination / (key + '-paired-comparisons.svg')).write_text(svg + '\n')
    print('Redrew two aggregate SVGs; recorded intervals retained, no resampling.')


if __name__ == '__main__':
    main()
