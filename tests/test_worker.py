import io
import uuid

from PIL import Image

from sam3_labeler.db import SessionLocal, init_db
from sam3_labeler.models import ImageAsset, LabelJob
from sam3_labeler.storage import get_storage
from sam3_labeler.worker import Worker


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (12, 10), color="white").save(buf, format="PNG")
    return buf.getvalue()


def test_worker_processes_job_with_mock_adapter() -> None:
    init_db()
    storage = get_storage()
    image_id = str(uuid.uuid4())
    storage_key = storage.put_bytes(f"test/{image_id}.png", _png_bytes(), "image/png")

    db = SessionLocal()
    try:
        db.add(ImageAsset(id=image_id, storage_key=storage_key, content_type="image/png", width=12, height=10))
        job = LabelJob(
            id=str(uuid.uuid4()),
            image_id=image_id,
            prompts=["helmet"],
            threshold=0.5,
            mask_threshold=0.5,
            status="queued",
        )
        db.add(job)
        db.commit()

        Worker().process_job(job.id)

        db.expire_all()
        processed = db.get(LabelJob, job.id)
        assert processed is not None
        assert processed.status == "succeeded"
        assert processed.annotations["categories"] == [{"id": 1, "name": "helmet"}]
        assert len(processed.annotations["annotations"]) == 1
    finally:
        db.close()

