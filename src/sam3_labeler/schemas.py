from typing import Literal

from pydantic import AnyHttpUrl, BaseModel, Field, model_validator


JobStatus = Literal["queued", "running", "succeeded", "failed"]


class ImageCreateUrl(BaseModel):
    image_url: AnyHttpUrl


class ImageResponse(BaseModel):
    image_id: str
    width: int | None = None
    height: int | None = None
    source_url: str | None = None
    storage_key: str | None = None


class LabelJobCreate(BaseModel):
    image_id: str | None = None
    image_url: AnyHttpUrl | None = None
    prompts: list[str] = Field(min_length=1)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    mask_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def require_one_image_source(self) -> "LabelJobCreate":
        if bool(self.image_id) == bool(self.image_url):
            raise ValueError("Provide exactly one of image_id or image_url")
        cleaned = [prompt.strip() for prompt in self.prompts if prompt.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty prompt is required")
        self.prompts = cleaned
        return self


class LabelJobResponse(BaseModel):
    job_id: str
    status: JobStatus


class LabelJobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    error: str | None = None
    image_id: str | None = None
    prompts: list[str]


class BatchItem(BaseModel):
    image_id: str | None = None
    image_url: AnyHttpUrl | None = None
    prompts: list[str] = Field(min_length=1)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    mask_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def require_one_image_source(self) -> "BatchItem":
        if bool(self.image_id) == bool(self.image_url):
            raise ValueError("Each item must provide exactly one of image_id or image_url")
        self.prompts = [prompt.strip() for prompt in self.prompts if prompt.strip()]
        if not self.prompts:
            raise ValueError("Each item needs at least one non-empty prompt")
        return self


class BatchCreate(BaseModel):
    items: list[BatchItem] = Field(min_length=1, max_length=500)


class BatchResponse(BaseModel):
    batch_id: str
    job_ids: list[str]


class BatchStatusResponse(BaseModel):
    batch_id: str
    job_ids: list[str]
    counts: dict[JobStatus, int]
