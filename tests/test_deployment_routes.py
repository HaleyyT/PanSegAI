import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pytest

from pansegai.inference.backends import BackendResult
from pansegai.web.app import create_app
from pansegai.web import deployment_routes as routes


@pytest.fixture
def upload_client(tmp_path, monkeypatch):
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps([
        {"train": ["pancreas_004"], "val": ["pancreas_028"]},
        {"train": [], "val": []},
        {"train": [], "val": []},
    ]))
    app = create_app(output_root=tmp_path / "outputs")
    app.state.deployment = SimpleNamespace(
        artifacts={"splits": splits},
        metadata={"fold": 0, "model_id": "test-model"},
        config_path=tmp_path / "config.json",
    )
    calls = []

    class FakeBackend:
        def __init__(self, configuration):
            pass

        def predict(self, image, *, device):
            calls.append(device)
            mask = np.zeros(image.shape, dtype=np.uint8)
            mask[1:3, 1:3, 1:3] = 1
            return BackendResult(
                nib.Nifti1Image(mask, image.affine),
                {"model_id": "test-model", "prediction_fold": 0},
            )

    monkeypatch.setattr(routes, "DeploymentBackend", FakeBackend)

    affine = np.diag([0.8, 0.8, 2.5, 1.0])
    image = tmp_path / "scan.nii.gz"
    reference = tmp_path / "reference.nii.gz"
    nib.save(
        nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), affine),
        image,
    )
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[1:3, 1:3, 1:3] = 1
    nib.save(nib.Nifti1Image(mask, affine), reference)
    return TestClient(app), image.read_bytes(), reference.read_bytes(), calls


def test_upload_without_reference_and_downloads(upload_client):
    client, image, _, calls = upload_client
    response = client.post(
        "/api/infer",
        files={"image": ("scan.nii.gz", image, "application/octet-stream")},
        data={"device": "cpu"},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert calls == ["cpu"]
    assert result["metrics"]["dice"] is None
    assert result["metrics"]["reference_available"] is False
    assert client.get(result["prediction_url"]).status_code == 200
    provenance = client.get(result["provenance_url"])
    assert provenance.status_code == 200
    assert provenance.json()["backend"]["model_id"] == "test-model"
    assert client.get(result["metrics_url"]).json() == result["metrics"]


def test_upload_with_reference_calculates_metrics(upload_client):
    client, image, reference, calls = upload_client
    response = client.post(
        "/api/infer",
        files={
            "image": ("pancreas_028_0000.nii.gz", image),
            "reference": ("pancreas_028.nii.gz", reference),
        },
        data={"device": "cpu"},
    )
    assert response.status_code == 200, response.text
    metrics = response.json()["metrics"]
    assert metrics["reference_available"] is True
    assert metrics["dice"] == pytest.approx(1.0)
    assert metrics["iou"] == pytest.approx(1.0)
    assert calls == ["cpu"]


def test_unavailable_msd_case_rejected_before_inference(upload_client):
    client, image, _, calls = upload_client
    response = client.post(
        "/api/infer",
        files={"image": ("pancreas_004_0000.nii.gz", image)},
    )
    assert response.status_code == 400
    assert calls == []


def test_volume_viewer_returns_distinct_slices_and_checks_bounds(upload_client):
    from io import BytesIO
    from PIL import Image

    client, image, _, _ = upload_client
    response = client.post(
        "/api/infer",
        files={"image": ("scan.nii.gz", image)},
        data={"device": "cpu"},
    )
    assert response.status_code == 200, response.text
    viewer = response.json()["viewer"]
    assert viewer["slice_count"] == 4
    assert 0 <= viewer["initial_slice"] < 4

    prefix = viewer["url_prefix"]
    background = client.get(f"{prefix}/0")
    foreground = client.get(f"{prefix}/1")
    assert background.status_code == foreground.status_code == 200
    assert foreground.headers["content-type"] == "image/png"

    with Image.open(BytesIO(background.content)) as picture:
        background_pixels = np.asarray(picture).copy()
    with Image.open(BytesIO(foreground.content)) as picture:
        foreground_pixels = np.asarray(picture).copy()

    # The fake prediction has foreground on slice 1, but none on slice 0.
    assert np.all(background_pixels[..., 0] == background_pixels[..., 1])
    assert np.any(foreground_pixels[..., 0] > foreground_pixels[..., 1])
    assert client.get(f"{prefix}/-1").status_code == 400
    assert client.get(f"{prefix}/4").status_code == 400
    assert client.get("/api/volume/not-a-job/0").status_code == 404


def test_saved_job_reopens_without_inference_or_current_model(upload_client):
    client, image, _, calls = upload_client
    result = client.post('/api/infer', files={'image': ('pancreas_028.nii.gz', image)},
                         data={'device': 'cpu'}).json()
    client.app.state.deployment = None
    restored = client.get('/api/jobs/' + result['job_id'])
    assert restored.status_code == 200
    assert restored.json() == result
    assert calls == ['cpu']
    assert restored.json()['metrics']['prediction_foreground_voxels'] == 8
    assert restored.json()['provenance']['runtime_seconds']['inference'] >= 0


def test_legacy_job_restores_from_artifacts_without_mutation(upload_client):
    client, image, _, calls = upload_client
    result = client.post('/api/infer', files={'image': ('scan.nii.gz', image)}).json()
    root = client.app.state.output_root / result['job_id']
    legacy = {'case_id': 'uploaded_scan', 'dice': None, 'reference_available': False}
    (root / 'metrics.json').write_text(json.dumps(legacy))
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    restored = client.get('/api/jobs/' + result['job_id'])
    assert restored.status_code == 200
    assert restored.json()['metrics']['prediction_foreground_voxels'] == 8
    assert restored.json()['viewer']['slice_count'] == 4
    assert before == {p.name: p.read_bytes() for p in root.iterdir()}
    assert len(calls) == 1


def test_saved_job_requires_complete_artifacts_and_valid_id(upload_client):
    client, image, _, calls = upload_client
    assert client.get('/api/jobs/not-a-job').status_code == 404
    assert client.get('/api/jobs/' + 'a' * 32).status_code == 404
    result = client.post('/api/infer', files={'image': ('scan.nii.gz', image)}).json()
    (client.app.state.output_root / result['job_id'] / 'prediction.json').unlink()
    assert client.get('/api/jobs/' + result['job_id']).status_code == 404
    assert len(calls) == 1


def test_physical_volume_respects_units(upload_client):
    client, image, _, _ = upload_client
    result = client.post('/api/infer', files={'image': ('scan.nii.gz', image)}).json()
    root = client.app.state.output_root / result['job_id']
    # Unknown units must not silently become millilitres.
    assert result['metrics']['prediction_foreground_volume_ml'] is None
    mask = nib.load(root / 'prediction.nii.gz')
    updated = nib.Nifti1Image(np.asarray(mask.dataobj), mask.affine, mask.header.copy())
    updated.header.set_xyzt_units('mm')
    nib.save(updated, root / 'prediction.nii.gz')
    restored = client.get('/api/jobs/' + result['job_id']).json()
    assert restored['metrics']['prediction_foreground_volume_ml'] == pytest.approx(0.0128)
