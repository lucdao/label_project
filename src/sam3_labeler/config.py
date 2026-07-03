from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_keys: str = Field(default="dev-api-key", validation_alias="API_KEYS")
    database_url: str = Field(default="sqlite:///./data/app.db", validation_alias="DATABASE_URL")
    redis_url: str = Field(default="redis://localhost:6379/0", validation_alias="REDIS_URL")
    queue_name: str = Field(default="sam3_label_jobs", validation_alias="QUEUE_NAME")

    storage_backend: str = Field(default="local", validation_alias="STORAGE_BACKEND")
    local_storage_dir: Path = Field(default=Path("./data/storage"), validation_alias="LOCAL_STORAGE_DIR")
    public_base_url: str | None = Field(default=None, validation_alias="PUBLIC_BASE_URL")

    s3_bucket: str = Field(default="sam3-labeler", validation_alias="S3_BUCKET")
    s3_endpoint_url: str | None = Field(default=None, validation_alias="S3_ENDPOINT_URL")
    aws_region: str = Field(default="us-east-1", validation_alias="AWS_DEFAULT_REGION")
    s3_auto_create_bucket: bool = Field(default=False, validation_alias="S3_AUTO_CREATE_BUCKET")

    sam3_backend: str = Field(default="mock", validation_alias="SAM3_BACKEND")
    sam3_model_version: str = Field(default="3.0", validation_alias="SAM3_MODEL_VERSION")
    sam3_max_num_objects: int = Field(default=0, validation_alias="SAM3_MAX_NUM_OBJECTS")
    model_id: str = Field(default="auto", validation_alias="MODEL_ID")
    hf_token: str | None = Field(default=None, validation_alias="HF_TOKEN")
    device: str = Field(default="cuda", validation_alias="DEVICE")

    max_image_bytes: int = Field(default=20 * 1024 * 1024, validation_alias="MAX_IMAGE_BYTES")
    request_limit_per_minute: int = Field(default=120, validation_alias="REQUEST_LIMIT_PER_MINUTE")
    job_timeout_seconds: int = Field(default=300, validation_alias="JOB_TIMEOUT_SECONDS")
    mask_png_enabled: bool = Field(default=True, validation_alias="MASK_PNG_ENABLED")

    @property
    def parsed_api_keys(self) -> set[str]:
        return {key.strip() for key in self.api_keys.split(",") if key.strip()}

    @property
    def resolved_model_id(self) -> str:
        if self.model_id and self.model_id.strip().lower() not in {"auto", "default"}:
            return self.model_id.strip()

        version = self.sam3_model_version.strip().lower()
        if version in {"3", "3.0", "sam3"}:
            return "facebook/sam3"
        if version in {"3.1", "sam3.1", "sam31"}:
            return "facebook/sam3.1"
        raise ValueError("SAM3_MODEL_VERSION must be one of: 3.0, 3.1")


@lru_cache
def get_settings() -> Settings:
    return Settings()
