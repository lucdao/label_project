import io
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from sqlalchemy import text
from sqlalchemy.orm import Session

from sam3_labeler.auth import require_api_key
from sam3_labeler.config import Settings, get_settings
from sam3_labeler.db import get_db, init_db
from sam3_labeler.models import Batch, ImageAsset, LabelJob
from sam3_labeler.queue import JobQueue
from sam3_labeler.schemas import (
    BatchCreate,
    BatchResponse,
    BatchStatusResponse,
    ImageCreateUrl,
    ImageResponse,
    LabelJobCreate,
    LabelJobResponse,
    LabelJobStatusResponse,
)
from sam3_labeler.storage import get_storage, guess_content_type


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="SAM3 Labeling API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready(db: Annotated[Session, Depends(get_db)]) -> dict[str, str]:
    db.execute(text("SELECT 1"))
    return {"status": "ready"}


@app.post("/v1/images", response_model=ImageResponse, dependencies=[Depends(require_api_key)])
async def create_image(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    file: UploadFile | None = File(default=None),
    image_url_form: str | None = Form(default=None, alias="image_url"),
) -> ImageResponse:
    image_url = image_url_form
    if file is None and request.headers.get("content-type", "").startswith("application/json"):
        payload = ImageCreateUrl.model_validate(await request.json())
        image_url = str(payload.image_url)

    if bool(file) == bool(image_url):
        raise HTTPException(status_code=400, detail="Provide exactly one of file or image_url")

    image_id = str(uuid.uuid4())
    storage = get_storage(settings)
    width = height = None
    storage_key = None
    content_type = None

    if file is not None:
        content = await file.read()
        if len(content) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail="Image exceeds MAX_IMAGE_BYTES")
        width, height = _validate_image(content)
        content_type = file.content_type or guess_content_type(file.filename)
        extension = _extension_for_content_type(content_type)
        storage_key = storage.put_bytes(f"images/{image_id}/original{extension}", content, content_type)

    asset = ImageAsset(
        id=image_id,
        source_url=image_url,
        storage_key=storage_key,
        content_type=content_type,
        width=width,
        height=height,
    )
    db.add(asset)
    db.commit()
    return ImageResponse(
        image_id=image_id,
        width=width,
        height=height,
        source_url=image_url,
        storage_key=storage_key,
    )


@app.post("/v1/label-jobs", response_model=LabelJobResponse, dependencies=[Depends(require_api_key)])
def create_label_job(
    payload: LabelJobCreate,
    db: Annotated[Session, Depends(get_db)],
) -> LabelJobResponse:
    if payload.image_id and not db.get(ImageAsset, payload.image_id):
        raise HTTPException(status_code=404, detail="image_id not found")
    job = _create_job(db, payload)
    JobQueue().enqueue(job.id)
    return LabelJobResponse(job_id=job.id, status=job.status)


@app.get("/v1/label-jobs/{job_id}", response_model=LabelJobStatusResponse, dependencies=[Depends(require_api_key)])
def get_label_job(job_id: str, db: Annotated[Session, Depends(get_db)]) -> LabelJobStatusResponse:
    job = db.get(LabelJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return LabelJobStatusResponse(
        job_id=job.id,
        status=job.status,
        error=job.error,
        image_id=job.image_id,
        prompts=job.prompts,
    )


@app.get("/v1/label-jobs/{job_id}/annotations", dependencies=[Depends(require_api_key)])
def get_annotations(job_id: str, db: Annotated[Session, Depends(get_db)]) -> JSONResponse:
    job = db.get(LabelJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status != "succeeded" or job.annotations is None:
        raise HTTPException(status_code=409, detail=f"job is {job.status}")
    return JSONResponse(job.annotations)


@app.post("/v1/batches", response_model=BatchResponse, dependencies=[Depends(require_api_key)])
def create_batch(payload: BatchCreate, db: Annotated[Session, Depends(get_db)]) -> BatchResponse:
    job_ids: list[str] = []
    queue = JobQueue()
    for item in payload.items:
        if item.image_id and not db.get(ImageAsset, item.image_id):
            raise HTTPException(status_code=404, detail=f"image_id not found: {item.image_id}")
        job = _create_job(db, LabelJobCreate.model_validate(item.model_dump()))
        job_ids.append(job.id)
        queue.enqueue(job.id)
    batch = Batch(id=str(uuid.uuid4()), job_ids=job_ids)
    db.add(batch)
    db.commit()
    return BatchResponse(batch_id=batch.id, job_ids=job_ids)


@app.get("/v1/batches/{batch_id}", response_model=BatchStatusResponse, dependencies=[Depends(require_api_key)])
def get_batch(batch_id: str, db: Annotated[Session, Depends(get_db)]) -> BatchStatusResponse:
    batch = db.get(Batch, batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="batch not found")
    counts = {"queued": 0, "running": 0, "succeeded": 0, "failed": 0}
    for job_id in batch.job_ids:
        job = db.get(LabelJob, job_id)
        if job:
            counts[job.status] += 1
    return BatchStatusResponse(batch_id=batch.id, job_ids=batch.job_ids, counts=counts)


def _create_job(db: Session, payload: LabelJobCreate) -> LabelJob:
    job = LabelJob(
        id=str(uuid.uuid4()),
        image_id=payload.image_id,
        image_url=str(payload.image_url) if payload.image_url else None,
        prompts=payload.prompts,
        threshold=payload.threshold,
        mask_threshold=payload.mask_threshold,
        status="queued",
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def _validate_image(content: bytes) -> tuple[int, int]:
    try:
        image = Image.open(io.BytesIO(content))
        image.verify()
        image = Image.open(io.BytesIO(content))
        return image.size
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc


def _extension_for_content_type(content_type: str) -> str:
    return {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
    }.get(content_type, ".bin")


async def download_image(url: str, settings: Settings) -> tuple[bytes, str]:
    async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
        response = await client.get(url)
        response.raise_for_status()
        content = response.content
    if len(content) > settings.max_image_bytes:
        raise ValueError("Image exceeds MAX_IMAGE_BYTES")
    content_type = response.headers.get("content-type", "application/octet-stream").split(";")[0]
    return content, content_type
