"""One portable HTML file: all axial slices, overlay controls and native-space 3D."""
from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import html
import json
import math

import nibabel as nib
import numpy as np

from pansegai.evaluation.geometry import validate_nifti_geometry
from pansegai.inference.io import load_nifti_image
from pansegai.web.slice_stack import export_slice_stack
from .surface import build_surface, viewer_asset, SurfaceLimitError, _digest

MAX_REPORT_VOXELS = 64_000_000
MAX_INLINE_BYTES = 128 * 1024 * 1024
MAX_AXIAL_SLICES = 2048


def _json(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')


def export_offline_report(image_path: Path, prediction_path: Path, output: Path, *,
                          modality: str | None = None, reference_path: Path | None = None,
                          metadata_path: Path | None = None, title: str = 'PanSegAI scan review') -> Path:
    """Export verified copies of display data; original volumes are never edited.

    Canonical display reorders/flips axes only. Full original-grid geometry and
    file identities remain embedded. Multi-label masks display all foreground.
    """
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != '.html':
        raise ValueError('Offline report output must be an .html file.')
    if output.exists():
        raise ValueError('Offline report already exists; choose a new output file.')
    paths = {'scan': Path(image_path).expanduser().resolve(), 'prediction': Path(prediction_path).expanduser().resolve()}
    if reference_path is not None:
        paths['reference'] = Path(reference_path).expanduser().resolve()
    identities = {key: _digest(path) for key, path in paths.items()}
    record = {}
    if metadata_path is not None:
        metadata_path = Path(metadata_path).expanduser().resolve()
        if metadata_path.stat().st_size > 1_048_576:
            raise ValueError('Run metadata is too large for the offline report.')
        record = json.loads(metadata_path.read_text(encoding='utf-8'))
        if not isinstance(record, dict) or not isinstance(record.get('input'), dict) or not isinstance(record.get('output'), dict):
            raise ValueError('Run metadata must identify the input and output files.')
        if record['input'].get('sha256') != identities['scan'] or record['output'].get('sha256') != identities['prediction']:
            raise ValueError('Run metadata hashes differ from the supplied scan or mask.')
        if modality is not None and record.get('modality') is not None and record['modality'] != modality:
            raise ValueError('Report modality conflicts with the recorded run.')
        modality = modality or record.get('modality')
    if modality not in {'CT', 'MRI_T2'}:
        raise ValueError('Declare CT or MRI_T2, or supply matching run metadata; modality is not guessed.')
    for path in paths.values():
        try:
            shape = nib.load(path).shape
        except (nib.filebasedimages.ImageFileError, EOFError) as exc:
            raise ValueError(f'Could not read report volume: {path.name}') from exc
        if len(shape) != 3 or any(n < 1 for n in shape):
            raise ValueError('Offline report requires non-empty 3D volumes.')
        if math.prod(shape) > MAX_REPORT_VOXELS:
            raise ValueError('Volume is too large for a single-file report; use the slice viewer or NIfTI files.')
    image = load_nifti_image(paths['scan'])
    if nib.as_closest_canonical(image).shape[2] > MAX_AXIAL_SLICES:
        raise ValueError('Too many axial slices for a single-file report; use the NIfTI files.')
    for key in ['prediction', *(['reference'] if reference_path is not None else [])]:
        mask = load_nifti_image(paths[key]); validate_nifti_geometry(mask, image)
        units = {volume.header.get_xyzt_units()[0] for volume in (image, mask)} - {'unknown'}
        if len(units) > 1:
            raise ValueError('Scan and mask spatial units conflict; report export refused.')
        values = np.asanyarray(mask.dataobj)
        allowed_labels = [0, 1] if modality == 'MRI_T2' else [0, 1, 2]
        if not np.isin(values, allowed_labels).all():
            raise ValueError(f'Report masks must contain finite labels {allowed_labels}; no thresholding is performed.')
    try:
        surface = build_surface(paths['prediction'], expected_sha256=identities['prediction'], foreground_labels=(1, 2))
        surface_html = viewer_asset('surface-panel.html').read_text(encoding='utf-8')
        surface_data = '<script id="surface-data" type="application/json">' + _json(surface) + '</script>'
    except (SurfaceLimitError, RuntimeError) as exc:
        surface_html = ('<section class="surface-shell"><div class="surface-heading">'
                        '<h2>3D prediction</h2><p>Explore the whole mask in physical space.</p></div>'
                        '<div class="surface-unavailable" role="status"><p>3D view unavailable: '
                        + html.escape(str(exc)) + '</p></div><div></div>'
                        '<p class="surface-note">Use the slice overlays or the saved mask. No components were removed.</p></section>')
        surface_data = ''
    with TemporaryDirectory(prefix='pansegai-report-') as directory:
        work = Path(directory)
        manifest = export_slice_stack(paths['scan'], paths['prediction'], paths.get('reference'), work, modality=modality)
        frames = []; encoded_bytes = 0
        for index in range(manifest['count']):
            frame = {}
            for key, suffix in [('scan', 'ct'), ('prediction', 'prediction'), *([('reference', 'reference')] if reference_path is not None else [])]:
                encoded = base64.b64encode((work/'slices'/f'{index:04d}_{suffix}.png').read_bytes()).decode('ascii')
                encoded_bytes += len(encoded)
                if encoded_bytes > MAX_INLINE_BYTES:
                    raise ValueError('Embedded slices exceed the single-file report size limit.')
                frame[key] = 'data:image/png;base64,' + encoded
            frames.append(frame)
    source = {'modality': modality, 'files': {key: {'filename': path.name, 'sha256': identities[key]} for key, path in paths.items()},
              'original_shape': list(image.shape), 'original_spacing': list(map(float, image.header.get_zooms()[:3])),
              'spatial_unit': image.header.get_xyzt_units()[0], 'original_affine': image.affine.tolist(),
              'display_orientation': 'RAS; axes reordered/flipped, no resampling',
              'reference_status': 'Provided for visual comparison' if reference_path else 'Not provided; accuracy not evaluated',
              'overlay_scope': 'All nonzero foreground labels; no mask edits',
              'runtime_seconds': record.get('runtime_seconds'), 'model_selection': record.get('model_selection'),
              'backend_checkpoint': record.get('backend', {}).get('checkpoint_sha256') if isinstance(record.get('backend'), dict) else None,
              'device': record.get('resolved_device'), 'code_revision': record.get('code_revision')}
    backend = record.get('backend') if isinstance(record.get('backend'), dict) else {}
    source['device'] = record.get('resolved_device') or backend.get('requested_device')
    members = backend.get('members') if isinstance(backend.get('members'), list) else []
    source['member_checkpoints'] = backend.get('member_checkpoint_sha256') or [
        {'fold': member.get('fold'), 'checkpoint_sha256': member.get('checkpoint_sha256')}
        for member in members if isinstance(member, dict)]
    foreground_voxels = int(sum(manifest['prediction_voxels_by_slice']))
    unit_factor = {'mm': 1., 'meter': 1000., 'micron': .001}.get(source['spatial_unit'])
    if unit_factor is None:
        manifest['spacing'] = manifest.pop('spacing_mm')
    else:
        manifest['spacing_mm'] = [value * unit_factor for value in manifest['spacing_mm']]
    manifest['source_spatial_unit'] = source['spatial_unit']
    volume_ml = foreground_voxels * abs(float(np.linalg.det(image.affine[:3, :3]))) * unit_factor**3 / 1000 if unit_factor is not None else None
    source.update(predicted_foreground_voxels=foreground_voxels, predicted_volume_ml=volume_ml, geometry_match='Shape, spacing and affine checked before export')
    from pansegai.inference.demo import live_binary_metrics, prediction_metrics
    comparison = None
    if reference_path is not None:
        comparison = live_binary_metrics(paths['prediction'], paths['reference'])
        for key, value in list(comparison.items()):
            if key.endswith('_ml'):
                comparison[key] = value * unit_factor**3 if unit_factor is not None else None
        if unit_factor is None:
            comparison['spacing'] = comparison.pop('spacing_mm')
            comparison['hd95_mm'] = None
        else:
            comparison['spacing_mm'] = [value * unit_factor for value in comparison['spacing_mm']]
            if comparison['hd95_mm'] is not None:
                comparison['hd95_mm'] *= unit_factor
        components = comparison['predicted_component_count']
    else:
        components = prediction_metrics(paths['prediction'])['predicted_component_count']
    source.update(comparison_metrics=comparison, predicted_component_count=components,
                  comparison_status='EVALUATED_SINGLE_CASE_FOREGROUND' if comparison is not None else 'NOT_EVALUATED_NO_REFERENCE')
    runtime = record.get('runtime_seconds')
    if isinstance(runtime, dict):
        runtime = runtime.get('total_until_metadata')
    runtime_label = f'{runtime:.1f} s' if type(runtime) in (int, float) and math.isfinite(runtime) and runtime >= 0 else 'Not recorded'
    def score(key):
        return f'{comparison[key]:.4f}' if comparison is not None and comparison.get(key) is not None else 'Not evaluated'
    hd95_label = (f"{comparison['hd95_mm']:.2f} mm" if comparison is not None and comparison.get('hd95_mm') is not None else
                  'Not evaluated' if comparison is None or unit_factor is None else 'Undefined (empty mask)')
    cards = [('Dice', score('dice')), ('HD95', hd95_label), ('IoU', score('iou')),
             ('Precision', score('precision')), ('Recall', score('recall')),
             ('Components', str(components)), ('Recorded runtime', runtime_label)]
    metrics_html = '<section class="offline-metrics" aria-labelledby="metrics-title"><h2 id="metrics-title">Measurements and comparison</h2><dl>' + ''.join(
        '<div><dt>' + html.escape(label) + '</dt><dd>' + html.escape(value) + '</dd></div>' for label, value in cards) + '</dl><p>' + (
        'Single-case foreground metrics computed from the supplied prediction and reference on their original grid. No new inference.' if comparison is not None else
        'Accuracy is not evaluated because no reference was supplied. Prediction volume and component count remain available.') + '</p></section>'
    volume_label = f'Predicted volume: {volume_ml:.2f} mL' if volume_ml is not None else 'Volume: spatial units unspecified'
    css = viewer_asset('report.css').read_text(encoding='utf-8') + viewer_asset('surface.css').read_text(encoding='utf-8')
    slices_html = viewer_asset('report-panel.html').read_text(encoding='utf-8')
    scripts = viewer_asset('report.js').read_text(encoding='utf-8') + '\n' + viewer_asset('surface.js').read_text(encoding='utf-8')
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; script-src \'unsafe-inline\'; style-src \'unsafe-inline\'; connect-src \'none\'; base-uri \'none\'; form-action \'none\'">'
            '<title>' + html.escape(title) + '</title><style>' + css + '</style></head><body><main>'
            '<header class="offline-header"><p class="offline-eyebrow">PANSEGAI · OFFLINE SCAN REVIEW</p><h1>' + html.escape(title) + '</h1>'
            '<p>Review the scan, compare masks and explore the surface. This file works offline.</p></header>'
            '<div class="offline-summary"><span>' + html.escape(modality) + '</span><span>' + str(manifest['count']) + ' axial slices</span><span>' + volume_label + '</span><span>' + html.escape(source['reference_status']) + '</span></div>'
            + '<div class="offline-grid">' + slices_html + surface_html + '</div>' + metrics_html
            + '<script id="report-evidence" type="application/json">' + _json(source) + '</script>'
            '<details><summary>Original geometry and run evidence</summary><pre>' + html.escape(json.dumps(source, indent=2, allow_nan=False)) + '</pre></details>'
            '<footer>Research use only. Not a clinical service. Display controls never change the source scan, prediction or measurements. This file contains scan-derived data.</footer>'
            '<script id="slice-data" type="application/json">' + _json({'manifest': manifest, 'frames': frames}) + '</script>' + surface_data + '<script>' + scripts + '</script></main></body></html>')
    if len(page.encode('utf-8')) > MAX_INLINE_BYTES:
        raise ValueError('Combined report exceeds the single-file report size limit.')
    if any(_digest(path) != identities[key] for key, path in paths.items()):
        raise ValueError('A source volume changed during report export; no report was written.')
    with output.open('x', encoding='utf-8') as stream:
        stream.write(page)
    return output
