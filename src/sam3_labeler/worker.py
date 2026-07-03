import asyncio
import io
import json
import signal
from datetime import datetime, timezone

import httpx
from PIL import Image
from sqlalchemy.orm import Session

from sam3_labeler.annotation_export import detections_to_coco, mask_to_png_bytes
from sam3_labeler.config import Settings, get_settings
from sam3_labeler.db import SessionLocal, init_db
from sam3_labeler.models import ImageAsset, LabelJob
from sam3_labeler.queue import JobQueue
from sam3_labeler.sam3_adapter import Sam3Adapter, create_sam3_adapter
from sam3_labeler.storage import Storage, get_storage


class Worker:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.queue = JobQueue(self.settings)
        self.storage = get_storage(self.settings)
        self.adapter = create_sam3_adapter(self.settings)
        self.running = True

    def stop(self, *_args: object) -> None:
        self.running = False

    def run_forever(self) -> None:
        init_db()
        while self.running:
            job_id = self.queue.pop(timeout=5)
            if job_id:
                self.process_job(job_id)

    def process_job(self, job_id: str) -> None:
        db = SessionLocal()
        try:
            job = db.get(LabelJob, job_id)
            if not job or job.status not in {"queued", "failed"}:
                return
            job.status = "running"
            job.started_at = datetime.now(timezone.utc)
            job.error = None
            db.commit()

            content = asyncio.run(_load_image_bytes(job, db, self.storage, self.settings))
            image = Image.open(io.BytesIO(content)).convert("RGB")
            width, height = image.size
            detections = self.adapter.predict(image, job.prompts, job.threshold, job.mask_threshold)

            mask_urls: list[str | None] = []
            if self.settings.mask_png_enabled:
                for idx, detection in enumerate(detections, start=1):
                    key = f"jobs/{job.id}/masks/{idx}.png"
                    self.storage.put_bytes(key, mask_to_png_bytes(detection.mask), "image/png")
                    mask_urls.append(self.storage.url_for(key))

            image_id = job.image_id or job.id
            annotations = detections_to_coco(
                image_id=image_id,
                width=width,
                height=height,
                detections=detections,
                mask_urls=mask_urls,
            )
            result_key = f"jobs/{job.id}/annotations.json"
            self.storage.put_bytes(
                result_key,
                json.dumps(annotations, ensure_ascii=False).encode("utf-8"),
                "application/json",
            )

            job.annotations = annotations
            job.result_key = result_key
            job.status = "succeeded"
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
        except Exception as exc:  # noqa: BLE001
            db.rollback()
            job = db.get(LabelJob, job_id)
            if job:
                job.status = "failed"
                job.error = str(exc)
                job.completed_at = datetime.now(timezone.utc)
                db.commit()
        finally:
            db.close()


async def _load_image_bytes(job: LabelJob, db: Session, storage: Storage, settings: Settings) -> bytes:
    if job.image_id:
        asset = db.get(ImageAsset, job.image_id)
        if not asset:
            raise ValueError("image_id not found")
        if asset.storage_key:
            return storage.get_bytes(asset.storage_key)
        if asset.source_url:
            return await _download(asset.source_url, settings)
    if job.image_url:
        return await _download(job.image_url, settings)
    raise ValueError("job has no image source")


async def _download(url: str, settings: Settings) -> bytes:
    async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
        response = await client.get(url)
        response.raise_for_status()
        content = response.content
    if len(content) > settings.max_image_bytes:
        raise ValueError("Image exceeds MAX_IMAGE_BYTES")
    return content


def main() -> None:
    worker = Worker()
    signal.signal(signal.SIGTERM, worker.stop)
    signal.signal(signal.SIGINT, worker.stop)
    worker.run_forever()


if __name__ == "__main__":
    main()

