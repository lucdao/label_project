import io
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Detection:
    prompt: str
    mask: np.ndarray
    box_xyxy: list[float]
    score: float


def binary_mask_to_rle(mask: np.ndarray) -> dict[str, object]:
    """COCO-compatible uncompressed RLE using Fortran-order flattening."""
    binary = np.asfortranarray(mask.astype(np.uint8))
    pixels = binary.reshape(-1, order="F")
    counts: list[int] = []
    last_value = 0
    run_length = 0
    for value in pixels:
        if int(value) == last_value:
            run_length += 1
        else:
            counts.append(run_length)
            run_length = 1
            last_value = int(value)
    counts.append(run_length)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def rle_to_binary_mask(rle: dict[str, object]) -> np.ndarray:
    height, width = rle["size"]
    values: list[int] = []
    value = 0
    for count in rle["counts"]:
        values.extend([value] * int(count))
        value = 1 - value
    return np.array(values, dtype=np.uint8).reshape((height, width), order="F")


def mask_to_png_bytes(mask: np.ndarray) -> bytes:
    image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def detections_to_coco(
    *,
    image_id: str,
    width: int | None,
    height: int | None,
    detections: list[Detection],
    mask_urls: list[str | None] | None = None,
) -> dict[str, object]:
    categories = []
    category_ids: dict[str, int] = {}
    annotations = []
    mask_urls = mask_urls or [None] * len(detections)

    for idx, detection in enumerate(detections, start=1):
        if detection.prompt not in category_ids:
            category_ids[detection.prompt] = len(category_ids) + 1
            categories.append({"id": category_ids[detection.prompt], "name": detection.prompt})
        x1, y1, x2, y2 = detection.box_xyxy
        annotations.append(
            {
                "id": idx,
                "image_id": image_id,
                "category_id": category_ids[detection.prompt],
                "prompt": detection.prompt,
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": detection.score,
                "segmentation": binary_mask_to_rle(detection.mask),
                "mask_url": mask_urls[idx - 1],
            }
        )

    return {
        "images": [{"id": image_id, "width": width, "height": height}],
        "categories": categories,
        "annotations": annotations,
    }

