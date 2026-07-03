FROM python:3.12-slim AS api-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

FROM api-base AS api
CMD ["uvicorn", "sam3_labeler.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime AS worker-gpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir "numpy>=1.26,<2" \
    && pip install --no-cache-dir "https://github.com/facebookresearch/sam3/archive/refs/heads/main.zip" \
    && pip install --no-cache-dir boto3 einops fastapi httpx pycocotools pydantic-settings python-multipart redis sqlalchemy "uvicorn[standard]" transformers
COPY src ./src
RUN pip install --no-cache-dir -e ".[sam3]" --no-deps

CMD ["python", "-m", "sam3_labeler.worker"]
