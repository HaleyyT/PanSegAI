"""Geometry, completeness and resource guarantees for the display-only mesh."""
import hashlib
import json
import re

import nibabel as nib
import numpy as np
import pytest

from pansegai.cli.main import main
from pansegai.visualization import surface


def save_mask(tmp_path, data, affine=None, unit='mm'):
    image = nib.Nifti1Image(data, np.eye(4) if affine is None else affine)
    image.header.set_xyzt_units(unit)
    path = tmp_path / 'mask.nii.gz'
    nib.save(image, path)
    return path


def test_single_voxel_oblique_reflected_affine_and_source_unchanged(tmp_path):
    data = np.zeros((6, 7, 8), dtype=np.uint8)
    data[2, 3, 4] = 1
    affine = np.array([[-2, .3, 0, 30], [0, 3, .2, -10], [.4, 0, 5, 60], [0, 0, 0, 1.]])
    path = save_mask(tmp_path, data, affine)
    before = path.read_bytes()
    mesh = surface.build_surface(path)
    points = np.asarray(mesh['positions']).reshape(-1, 3)
    # A single foreground voxel has six half-voxel crossings. This independently
    # checks crop/padding offset, spacing, rotation/shear, translation and reflection.
    voxel_crossings = np.array([np.array([2, 3, 4.]) + sign*np.eye(3)[axis] / 2
                                for axis in range(3) for sign in [-1, 1]])
    expected = nib.affines.apply_affine(nib.load(path).affine, voxel_crossings)
    assert len(points) == 6
    for point in expected:
        assert np.min(np.linalg.norm(points - point, axis=1)) < 1e-5
    np.testing.assert_allclose(np.linalg.norm(np.asarray(mesh['normals']).reshape(-1, 3), axis=1), 1, atol=1e-6)
    assert path.read_bytes() == before
    assert mesh['mask_sha256'] == hashlib.sha256(before).hexdigest()
    assert mesh['component_filtering'] is False and mesh['smoothing'] is False


def test_disconnected_one_voxel_component_and_boundary_foreground_retained(tmp_path):
    data = np.zeros((12, 12, 12), dtype=np.uint8)
    data[:3, :4, :5] = 1
    data[10, 10, 10] = 1
    mesh = surface.build_surface(save_mask(tmp_path, data))
    points = np.asarray(mesh['positions']).reshape(-1, 3)
    # Count mesh components by triangle connectivity, including the tiny island.
    parents = list(range(len(points)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for a, b, c in np.asarray(mesh['indices']).reshape(-1, 3):
        parents[find(int(b))] = find(int(a))
        parents[find(int(c))] = find(int(a))
    assert len({find(i) for i in range(len(points))}) == 2
    np.testing.assert_allclose(points.min(axis=0), [-.5, -.5, -.5])
    np.testing.assert_allclose(points.max(axis=0), [10.5, 10.5, 10.5])
    assert mesh['foreground_voxels'] == 61


def test_full_mask_is_closed_and_empty_mask_has_no_fake_geometry(tmp_path):
    mesh = surface.build_surface(save_mask(tmp_path, np.ones((2, 3, 4), dtype=np.uint8)))
    np.testing.assert_allclose(mesh['bounds'], [[-.5, -.5, -.5], [1.5, 2.5, 3.5]])
    faces = np.asarray(mesh['indices']).reshape(-1, 3)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2), 'Padding should close the surface even at the image border'
    empty = surface.build_surface(save_mask(tmp_path, np.zeros((2, 3, 4), dtype=np.uint8)))
    assert empty['foreground_voxels'] == 0
    assert empty['positions'] == empty['normals'] == empty['indices'] == []
    assert empty['bounds'] is None


def test_smoothing_only_changes_bounded_display_vertices(tmp_path):
    data=np.zeros((8,8,8),dtype=np.uint8);data[1:5,1:5,1:5]=1;data[7,7,7]=1
    path=save_mask(tmp_path,data,np.diag([1,2,4,1]))
    before=path.read_bytes();mesh=surface.build_surface(path)
    raw=np.asarray(mesh['positions']).reshape(-1,3);smooth=np.asarray(mesh['smooth_positions']).reshape(-1,3)
    assert raw.shape==smooth.shape
    assert np.linalg.norm(smooth-raw,axis=1).max()<=.350002
    assert np.any(np.linalg.norm(smooth-raw,axis=1)>1e-4)
    assert path.read_bytes()==before and mesh['foreground_voxels']==65
    assert len(mesh['smooth_normals'])==len(mesh['normals'])


@pytest.mark.parametrize('unit,factor,expected_unit', [('mm', 1, 'mm'), ('meter', 1000, 'mm'), ('micron', .001, 'mm'), ('unknown', 1, 'unknown')])
def test_declared_units_and_unspecified_units(tmp_path, unit, factor, expected_unit):
    mesh = surface.build_surface(save_mask(tmp_path, np.ones((2, 2, 2), dtype=np.uint8), unit=unit))
    np.testing.assert_allclose(mesh['bounds'], np.array([[-.5]*3, [1.5]*3])*factor)
    assert mesh['spatial_unit'] == expected_unit


@pytest.mark.parametrize('data', [np.ones((2, 2, 2, 2), dtype=np.uint8), np.full((2, 2, 2), 2, dtype=np.uint8), np.full((2, 2, 2), .5, dtype=np.float32), np.full((2, 2, 2), np.nan, dtype=np.float32)])
def test_invalid_masks_refused(tmp_path, data):
    with pytest.raises(ValueError):
        surface.build_surface(save_mask(tmp_path, data))


def test_limits_and_recorded_hash_fail_without_partial_mesh(tmp_path, monkeypatch):
    path = save_mask(tmp_path, np.ones((3, 3, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match='SHA-256'):
        surface.build_surface(path, expected_sha256='0'*64)
    for constant in ['MAX_INPUT_VOXELS', 'MAX_CROP_VOXELS', 'MAX_TRIANGLES']:
        with monkeypatch.context() as patch:
            patch.setattr(surface, constant, 1)
            with pytest.raises(surface.SurfaceLimitError):
                surface.build_surface(path)


def test_cli_export_is_standalone_and_never_overwrites(tmp_path, capsys):
    path = save_mask(tmp_path, np.ones((2, 2, 2), dtype=np.uint8))
    output = tmp_path / 'prediction.html'
    assert main(['visualize-3d', '--mask', str(path), '--output', str(output)]) == 0
    content = output.read_text()
    mesh = json.loads(re.search(r'<script id="surface-data" type="application/json">(.*?)</script>', content, re.S)[1])
    assert mesh['mask_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert 'getContext(\'webgl\'' in content
    assert '<script src=' not in content and '<link ' not in content
    before = output.read_bytes()
    assert main(['visualize-3d', '--mask', str(path), '--output', str(output)]) == 2
    assert output.read_bytes() == before
    assert 'Could not create 3D view' in capsys.readouterr().err


def test_template_in_live_page_and_safe_title(tmp_path):
    root = surface.viewer_asset('surface-panel.html')
    assert root.read_text() in surface.viewer_asset('live.html').read_text()
    mesh = surface.build_surface(save_mask(tmp_path, np.zeros((2, 2, 2), dtype=np.uint8)))
    content = surface.standalone_html(mesh, title='</script><img src=x onerror=alert(1)>')
    assert '&lt;/script&gt;&lt;img' in content
    assert '<img src=x' not in content


def test_render3d_keeps_raw_affine_geometry_and_shared_smoothing_control(tmp_path):
    data=np.zeros((4,5,6),dtype=np.uint8);data[1,2,3]=2
    affine=np.array([[-2,.2,0,30],[0,3,0,-10],[0,0,4,60],[0,0,0,1.]])
    path=save_mask(tmp_path,data,affine);before=path.read_bytes();folder=tmp_path/'rendered'
    assert main(['render3d','--mask',str(path),'--out',str(folder),'--title','Pancreas → 3D'])==0
    mesh=json.loads((folder/'surface.json').read_text())
    expected=nib.affines.apply_affine(nib.load(path).affine,np.array([[1,2,3.]+sign*np.eye(3)[axis]/2 for axis in range(3) for sign in [-1,1]]))
    points=np.asarray(mesh['vertices'])
    for point in expected:assert np.min(np.linalg.norm(points-point,axis=1))<1e-5
    assert path.read_bytes()==before and mesh['provenance']['foreground_voxels']==1
    page=(folder/'index.html').read_text(encoding='utf-8')
    assert 'Pancreas → 3D' in page and 'data-surface-smooth' in page
    assert (folder/'surface.png').is_file() and (folder/'surface.obj').is_file()
    assert main(['render3d','--mask',str(path),'--out',str(folder)])==2
