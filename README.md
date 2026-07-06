# SAM3 Labeling API

Async image labeling service for `facebook/sam3`: clients upload or reference images, create text-prompt labeling jobs, and receive COCO-style segmentation annotations.

## Local quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn sam3_labeler.main:app --reload
```

Default dev auth key is `dev-api-key`.

```bash
curl -H "X-API-Key: dev-api-key" http://127.0.0.1:18080/health
```

Run a worker in another shell:

```bash
python3 -m sam3_labeler.worker
```

By default, `SAM3_BACKEND=mock` and `STORAGE_BACKEND=local` so the service can be tested without GPU/Hugging Face access. For production, use `SAM3_BACKEND=transformers` or `SAM3_BACKEND=official`, set `HF_TOKEN`, accept the gated Hugging Face model terms for `facebook/sam3`, and run the worker on a CUDA GPU.

## Main endpoints

- `POST /v1/images`: multipart upload with `file`, or JSON body with `image_url`.
- `POST /v1/label-jobs`: create an async labeling job.
- `GET /v1/label-jobs/{job_id}`: check job status.
- `GET /v1/label-jobs/{job_id}/annotations`: fetch COCO-style annotations.
- `POST /v1/batches`: create many jobs.
- `GET /v1/batches/{batch_id}`: aggregate batch status.

## Production environment

Important variables:

- `API_KEYS`: comma-separated public API keys.
- `DATABASE_URL`: SQLAlchemy URL, for example Postgres in cloud or SQLite locally.
- `REDIS_URL`: Redis queue URL.
- `STORAGE_BACKEND=s3`
- `S3_BUCKET`, `S3_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`
- `SAM3_BACKEND=transformers`
- `MODEL_ID=facebook/sam3`
- `HF_TOKEN`: Hugging Face token with accepted gated-model access.

## Docker

```bash
docker compose up --build
```

The compose file starts API, worker, Redis, and MinIO. The worker defaults to mock inference; set SAM3 env vars and GPU runtime for real inference.

For a production worker image with Transformers/PyTorch dependencies:

```bash
docker build --target worker-gpu -t sam3-labeler-worker:gpu .
```

The worker image uses the official PyTorch CUDA 12.8 runtime base so it works with NVIDIA driver/CUDA 12.8 hosts such as this RTX 4060 Ti setup. Avoid the default PyPI torch wheel here because newer releases may pull CUDA 13 wheels that require a newer driver.
