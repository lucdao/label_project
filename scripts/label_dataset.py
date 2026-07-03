#!/usr/bin/env python3
import argparse
import json
import sys
import time
from pathlib import Path

import httpx


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label an image folder through the SAM3 Labeling API.")
    parser.add_argument("--input-dir", default="/mnt/data/label_project/data/ima")
    parser.add_argument("--output-dir", default="/mnt/data/label_project/data/labels")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="dev-api-key")
    parser.add_argument("--prompt", action="append", default=None, help="Text prompt. Repeat for multiple prompts.")
    parser.add_argument(
        "--merge-class",
        default="car",
        help="Merge all returned prompt categories into this single class in JSON output. Use empty value to disable.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    parser.add_argument("--batch-size", type=int, default=8, help="Number of images to enqueue before polling results.")
    parser.add_argument(
        "--max-pending",
        type=int,
        default=None,
        help="Stream jobs and keep at most this many queued/running jobs. Overrides batch-size when set.",
    )
    parser.add_argument("--request-retries", type=int, default=8)
    parser.add_argument("--request-backoff", type=float, default=2.0)
    parser.add_argument("--enqueue-delay", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Re-run images even when JSON/TXT already exist.")
    return parser.parse_args()


def list_images(input_dir: Path, limit: int | None) -> list[Path]:
    images = sorted(path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if limit is not None:
        images = images[:limit]
    return images


def upload_image(client: httpx.Client, api_url: str, image_path: Path) -> str:
    retries = int(getattr(client, "_sam3_request_retries", 8))
    backoff = float(getattr(client, "_sam3_request_backoff", 2.0))
    for attempt in range(retries + 1):
        with image_path.open("rb") as image_file:
            response = client.post(
                f"{api_url}/v1/images",
                files={"file": (image_path.name, image_file, content_type_for(image_path))},
            )
        if response.status_code != 429:
            response.raise_for_status()
            return response.json()["image_id"]
        if attempt >= retries:
            response.raise_for_status()
        retry_after = response.headers.get("Retry-After")
        delay = float(retry_after) if retry_after else backoff * (attempt + 1)
        time.sleep(delay)
    raise RuntimeError("unreachable upload retry loop")


def create_job(
    client: httpx.Client,
    api_url: str,
    image_id: str,
    prompts: list[str],
    threshold: float,
    mask_threshold: float,
) -> str:
    response = request_with_retries(
        client,
        "POST",
        f"{api_url}/v1/label-jobs",
        json={
            "image_id": image_id,
            "prompts": prompts,
            "threshold": threshold,
            "mask_threshold": mask_threshold,
        },
    )
    return response.json()["job_id"]


def wait_for_job(client: httpx.Client, api_url: str, job_id: str, poll_seconds: float, timeout_seconds: float) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while True:
        response = request_with_retries(client, "GET", f"{api_url}/v1/label-jobs/{job_id}")
        payload = response.json()
        status = payload["status"]
        if status == "succeeded":
            annotations = request_with_retries(client, "GET", f"{api_url}/v1/label-jobs/{job_id}/annotations")
            return annotations.json()
        if status == "failed":
            raise RuntimeError(payload.get("error") or f"job {job_id} failed")
        if time.monotonic() > deadline:
            raise TimeoutError(f"job {job_id} timed out after {timeout_seconds} seconds")
        time.sleep(poll_seconds)


def get_job_status(client: httpx.Client, api_url: str, job_id: str) -> dict:
    response = request_with_retries(client, "GET", f"{api_url}/v1/label-jobs/{job_id}")
    return response.json()


def get_annotations(client: httpx.Client, api_url: str, job_id: str) -> dict:
    response = request_with_retries(client, "GET", f"{api_url}/v1/label-jobs/{job_id}/annotations")
    return response.json()


def request_with_retries(client: httpx.Client, method: str, url: str, **kwargs) -> httpx.Response:
    retries = int(getattr(client, "_sam3_request_retries", 8))
    backoff = float(getattr(client, "_sam3_request_backoff", 2.0))
    for attempt in range(retries + 1):
        response = client.request(method, url, **kwargs)
        if response.status_code != 429:
            response.raise_for_status()
            return response
        if attempt >= retries:
            response.raise_for_status()
        retry_after = response.headers.get("Retry-After")
        delay = float(retry_after) if retry_after else backoff * (attempt + 1)
        time.sleep(delay)
    raise RuntimeError("unreachable retry loop")


def write_outputs(annotation: dict, json_path: Path, txt_path: Path, merge_class: str | None = "car") -> int:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    if merge_class:
        annotation = merge_annotations_to_single_class(annotation, merge_class)
    json_path.write_text(json.dumps(annotation, ensure_ascii=False, indent=2), encoding="utf-8")

    boxes = []
    for item in annotation.get("annotations", []):
        box = item.get("bbox_xyxy")
        if not box and item.get("bbox"):
            x, y, width, height = item["bbox"]
            box = [x, y, x + width, y + height]
        if box:
            boxes.append(" ".join(format_number(value) for value in box[:4]))
    txt_path.write_text("\n".join(boxes) + ("\n" if boxes else ""), encoding="utf-8")
    return len(boxes)


def merge_annotations_to_single_class(annotation: dict, class_name: str) -> dict:
    merged = dict(annotation)
    merged["categories"] = [{"id": 1, "name": class_name}]
    merged_annotations = []

    for item in annotation.get("annotations", []):
        merged_item = dict(item)
        original_prompt = merged_item.get("prompt")
        if original_prompt and original_prompt != class_name:
            merged_item["source_prompt"] = original_prompt
        merged_item["category_id"] = 1
        merged_item["prompt"] = class_name
        merged_annotations.append(merged_item)

    merged["annotations"] = merged_annotations
    return merged


def content_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "application/octet-stream"


def format_number(value: object) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.3f}".rstrip("0").rstrip(".")


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    json_dir = output_dir / "json"
    txt_dir = output_dir / "bbox_txt"
    prompts = args.prompt or ["product"]
    merge_class = args.merge_class.strip() or None

    images = list_images(input_dir, args.limit)
    if not images:
        print(f"No images found in {input_dir}", file=sys.stderr)
        return 1

    headers = {"X-API-Key": args.api_key}
    completed = 0
    failed = 0
    pending_items = [
        (index, image_path)
        for index, image_path in enumerate(images, start=1)
        if args.force
        or not ((json_dir / f"{image_path.stem}.json").exists() and (txt_dir / f"{image_path.stem}.txt").exists())
    ]
    skipped = len(images) - len(pending_items)
    for index, image_path in enumerate(images, start=1):
        json_path = json_dir / f"{image_path.stem}.json"
        txt_path = txt_dir / f"{image_path.stem}.txt"
        if not args.force and json_path.exists() and txt_path.exists():
            print(f"[{index}/{len(images)}] skip {image_path.name}")

    with httpx.Client(headers=headers, timeout=120.0) as client:
        client._sam3_request_retries = args.request_retries
        client._sam3_request_backoff = args.request_backoff
        if args.max_pending is not None:
            completed, failed = run_streaming(
                client=client,
                args=args,
                pending_items=pending_items,
                image_count=len(images),
                json_dir=json_dir,
                txt_dir=txt_dir,
                prompts=prompts,
                merge_class=merge_class,
            )
            total_completed = skipped + completed
            print(f"completed={total_completed} newly_completed={completed} skipped={skipped} failed={failed} output={output_dir}")
            return 0 if failed == 0 else 2

        for batch_start in range(0, len(pending_items), args.batch_size):
            batch = pending_items[batch_start : batch_start + args.batch_size]
            jobs = []
            print(f"batch {batch_start // args.batch_size + 1}: enqueue {len(batch)} images", flush=True)

            for index, image_path in batch:
                print(f"[{index}/{len(images)}] enqueue {image_path.name}", flush=True)
                try:
                    image_id = upload_image(client, args.api_url, image_path)
                    job_id = create_job(
                        client,
                        args.api_url,
                        image_id,
                        prompts,
                        args.threshold,
                        args.mask_threshold,
                    )
                    jobs.append(
                        {
                            "index": index,
                            "image_path": image_path,
                            "job_id": job_id,
                            "deadline": time.monotonic() + args.timeout_seconds,
                        }
                    )
                    if args.enqueue_delay > 0:
                        time.sleep(args.enqueue_delay)
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    write_error(json_dir, image_path, exc)
                    print(f"[{index}/{len(images)}] failed enqueue {image_path.name}: {exc}", file=sys.stderr, flush=True)

            while jobs:
                remaining = []
                for job in jobs:
                    index = job["index"]
                    image_path = job["image_path"]
                    job_id = job["job_id"]
                    try:
                        status_payload = get_job_status(client, args.api_url, job_id)
                        status = status_payload["status"]
                        if status == "succeeded":
                            annotation = get_annotations(client, args.api_url, job_id)
                            box_count = write_outputs(
                                annotation,
                                json_dir / f"{image_path.stem}.json",
                                txt_dir / f"{image_path.stem}.txt",
                                merge_class,
                            )
                            print(f"[{index}/{len(images)}] done boxes={box_count}", flush=True)
                            completed += 1
                        elif status == "failed":
                            failed += 1
                            write_error(json_dir, image_path, RuntimeError(status_payload.get("error") or "job failed"))
                            print(
                                f"[{index}/{len(images)}] failed {image_path.name}: {status_payload.get('error')}",
                                file=sys.stderr,
                                flush=True,
                            )
                        elif time.monotonic() > job["deadline"]:
                            failed += 1
                            error = TimeoutError(f"job {job_id} timed out after {args.timeout_seconds} seconds")
                            write_error(json_dir, image_path, error)
                            print(f"[{index}/{len(images)}] failed {image_path.name}: {error}", file=sys.stderr, flush=True)
                        else:
                            remaining.append(job)
                    except Exception as exc:  # noqa: BLE001
                        failed += 1
                        write_error(json_dir, image_path, exc)
                        print(f"[{index}/{len(images)}] failed poll {image_path.name}: {exc}", file=sys.stderr, flush=True)
                jobs = remaining
                if jobs:
                    print(f"batch pending={len(jobs)} completed={completed} failed={failed}", flush=True)
                    time.sleep(args.poll_seconds)

    total_completed = skipped + completed
    print(f"completed={total_completed} newly_completed={completed} skipped={skipped} failed={failed} output={output_dir}")
    return 0 if failed == 0 else 2


def run_streaming(
    client: httpx.Client,
    args: argparse.Namespace,
    pending_items: list[tuple[int, Path]],
    image_count: int,
    json_dir: Path,
    txt_dir: Path,
    prompts: list[str],
    merge_class: str | None,
) -> tuple[int, int]:
    max_pending = max(1, args.max_pending)
    next_item = 0
    completed = 0
    failed = 0
    jobs: list[dict] = []

    print(f"streaming: max_pending={max_pending} images={len(pending_items)}", flush=True)
    while next_item < len(pending_items) or jobs:
        while next_item < len(pending_items) and len(jobs) < max_pending:
            index, image_path = pending_items[next_item]
            next_item += 1
            print(f"[{index}/{image_count}] enqueue {image_path.name}", flush=True)
            try:
                image_id = upload_image(client, args.api_url, image_path)
                job_id = create_job(
                    client,
                    args.api_url,
                    image_id,
                    prompts,
                    args.threshold,
                    args.mask_threshold,
                )
                jobs.append(
                    {
                        "index": index,
                        "image_path": image_path,
                        "job_id": job_id,
                        "deadline": time.monotonic() + args.timeout_seconds,
                    }
                )
                if args.enqueue_delay > 0:
                    time.sleep(args.enqueue_delay)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                write_error(json_dir, image_path, exc)
                print(f"[{index}/{image_count}] failed enqueue {image_path.name}: {exc}", file=sys.stderr, flush=True)

        if not jobs:
            continue

        remaining = []
        for job in jobs:
            index = job["index"]
            image_path = job["image_path"]
            job_id = job["job_id"]
            try:
                status_payload = get_job_status(client, args.api_url, job_id)
                status = status_payload["status"]
                if status == "succeeded":
                    annotation = get_annotations(client, args.api_url, job_id)
                    box_count = write_outputs(
                        annotation,
                        json_dir / f"{image_path.stem}.json",
                        txt_dir / f"{image_path.stem}.txt",
                        merge_class,
                    )
                    completed += 1
                    print(
                        f"[{index}/{image_count}] done boxes={box_count} "
                        f"pending={len(jobs) - 1} completed={completed} failed={failed}",
                        flush=True,
                    )
                elif status == "failed":
                    failed += 1
                    write_error(json_dir, image_path, RuntimeError(status_payload.get("error") or "job failed"))
                    print(
                        f"[{index}/{image_count}] failed {image_path.name}: {status_payload.get('error')}",
                        file=sys.stderr,
                        flush=True,
                    )
                elif time.monotonic() > job["deadline"]:
                    failed += 1
                    error = TimeoutError(f"job {job_id} timed out after {args.timeout_seconds} seconds")
                    write_error(json_dir, image_path, error)
                    print(f"[{index}/{image_count}] failed {image_path.name}: {error}", file=sys.stderr, flush=True)
                else:
                    remaining.append(job)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                write_error(json_dir, image_path, exc)
                print(f"[{index}/{image_count}] failed poll {image_path.name}: {exc}", file=sys.stderr, flush=True)
        jobs = remaining
        if jobs:
            print(
                f"stream pending={len(jobs)} queued_next={next_item}/{len(pending_items)} "
                f"completed={completed} failed={failed}",
                flush=True,
            )
            time.sleep(args.poll_seconds)

    return completed, failed


def write_error(json_dir: Path, image_path: Path, exc: Exception) -> None:
    error_path = json_dir / f"{image_path.stem}.error.json"
    error_path.parent.mkdir(parents=True, exist_ok=True)
    error_path.write_text(json.dumps({"image": str(image_path), "error": str(exc)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
