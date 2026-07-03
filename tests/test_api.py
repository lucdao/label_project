import io

from fastapi.testclient import TestClient
from PIL import Image

from sam3_labeler.main import app


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color="white").save(buf, format="PNG")
    return buf.getvalue()


def test_auth_required() -> None:
    with TestClient(app) as client:
        response = client.get("/v1/label-jobs/nope")

        assert response.status_code == 401


def test_upload_image_and_validate_job_payload() -> None:
    headers = {"X-API-Key": "dev-api-key"}
    with TestClient(app) as client:
        upload = client.post(
            "/v1/images",
            headers=headers,
            files={"file": ("test.png", _png_bytes(), "image/png")},
        )
        assert upload.status_code == 200
        image_id = upload.json()["image_id"]

        bad = client.post(
            "/v1/label-jobs",
            headers=headers,
            json={"image_id": image_id, "image_url": "https://example.com/a.png", "prompts": ["helmet"]},
        )
        assert bad.status_code == 422
