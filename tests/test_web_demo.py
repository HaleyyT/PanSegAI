from pathlib import Path

from fastapi.testclient import TestClient

from pansegai.web.app import create_app


def test_ui_only_server_reports_configuration_required(tmp_path: Path) -> None:
    client = TestClient(create_app(output_root=tmp_path / "outputs"))

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "deployment": None,
        "inference_endpoint": "/api/demo",
        "status": "configuration_required",
        "inference_ready": False,
        "configuration_error": None,
        "run_id": None,
        "target_version": None,
        "evidence_status": None,
    }


def test_frontend_is_served_without_a_placeholder_prediction(tmp_path: Path) -> None:
    client = TestClient(create_app(output_root=tmp_path / "outputs"))

    response = client.get("/")

    assert response.status_code == 200
    assert "Run unseen-fold segmentation" in response.text
    assert "RESEARCH USE ONLY" in response.text
    assert "placeholder mask" not in response.text.lower()


def test_frontend_support_files_are_served_for_the_reviewable_ui(
    tmp_path: Path,
) -> None:
    client = TestClient(create_app(output_root=tmp_path / "outputs"))

    stylesheet = client.get("/live.css")
    javascript = client.get("/live.js")

    assert stylesheet.status_code == 200
    assert stylesheet.headers["content-type"].startswith("text/css")
    assert ".viewer-stage" in stylesheet.text
    assert javascript.status_code == 200
    assert javascript.headers["content-type"].startswith("text/javascript")
    assert "function preflight" in javascript.text


def test_inference_is_rejected_before_upload_when_bundle_is_missing(tmp_path: Path) -> None:
    client = TestClient(create_app(output_root=tmp_path / "outputs"))

    response = client.post(
        "/api/demo",
        data={"case_id": "pancreas_037", "device": "cpu"},
        files={
            "image": ("pancreas_037_0000.nii.gz", b"not-read", "application/gzip"),
            "reference": ("pancreas_037.nii.gz", b"not-read", "application/gzip"),
        },
    )

    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]
    assert list((tmp_path / "outputs").iterdir()) == []


def test_result_download_allowlist_blocks_unknown_paths(tmp_path: Path) -> None:
    client = TestClient(create_app(output_root=tmp_path / "outputs"))

    response = client.get("/api/results/not-a-job/../../pyproject.toml")

    assert response.status_code == 404
