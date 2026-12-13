"""The demo page makes the limits of its user selector clear."""

from fastapi.testclient import TestClient

from policypilot.api.main import create_app


def test_dashboard_serves_page_and_labels_demo_identity():
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "PolicyPilot" in response.text
    assert "not authentication" in response.text
    assert 'value="lena"' in response.text
