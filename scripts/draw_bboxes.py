#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

COLORS = [
    (255, 70, 70),
    (70, 160, 255),
    (60, 210, 120),
    (255, 190, 60),
    (190, 90, 255),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw bbox annotations on an image or a whole folder of images.")
    parser.add_argument("--image", required=True, help="Image file OR a directory of images.")
    parser.add_argument("--txt", help="TXT file with x1 y1 x2 y2 or class_id x1 y1 x2 y2 per line.")
    parser.add_argument("--json", help="Annotation JSON file OR a directory of JSON files.")
    parser.add_argument("--output", required=True, help="Output image file OR output directory (batch mode).")
    parser.add_argument("--classes", help="Optional classes.txt mapping class_id to class name for TXT mode.")
    return parser.parse_args()


def load_boxes(
    txt_path: str | None,
    json_path: str | None,
    classes_path: str | None = None,
) -> list[tuple[list[float], str | None, float | None]]:
    if json_path:
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        categories = {item["id"]: item["name"] for item in payload.get("categories", [])}
        boxes = []
        for item in payload.get("annotations", []):
            box = item.get("bbox_xyxy")
            if not box and item.get("bbox"):
                x, y, width, height = item["bbox"]
                box = [x, y, x + width, y + height]
            if box:
                label = item.get("prompt") or categories.get(item.get("category_id"))
                boxes.append(([float(value) for value in box[:4]], label, item.get("score")))
        return boxes
    if not txt_path:
        raise ValueError("Provide --txt or --json")
    classes = load_classes(classes_path)
    boxes = []
    for line in Path(txt_path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            class_id = int(float(parts[0]))
            label = classes.get(class_id, str(class_id))
            boxes.append(([float(value) for value in parts[1:5]], label, None))
        elif len(parts) >= 4:
            boxes.append(([float(value) for value in parts[:4]], None, None))
    return boxes


def load_classes(classes_path: str | None) -> dict[int, str]:
    if not classes_path:
        return {}
    classes: dict[int, str] = {}
    for line in Path(classes_path).read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if not parts:
            continue
        if len(parts) == 1:
            classes[len(classes)] = parts[0]
            continue
        classes[int(parts[0])] = parts[1]
    return classes


def draw_boxes(image_path: str, boxes: list[tuple[list[float], str | None, float | None]], output_path: str) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    for index, (box, label, score) in enumerate(boxes):
        color = COLORS[index % len(COLORS)]
        x1, y1, x2, y2 = box
        x1 = max(0, min(image.width - 1, x1))
        y1 = max(0, min(image.height - 1, y1))
        x2 = max(0, min(image.width - 1, x2))
        y2 = max(0, min(image.height - 1, y2))
        draw.rectangle((x1, y1, x2, y2), outline=(*color, 255), width=4)
        text = label or str(index + 1)
        if score is not None:
            text = f"{text} {float(score):.2f}"
        left, top, right, bottom = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle((left, max(0, top - 2), right + 6, bottom + 4), fill=(*color, 210))
        draw.text((x1 + 3, max(0, y1 + 1)), text, fill=(255, 255, 255), font=font)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def find_image_for_stem(image_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    # Case-insensitive / other-extension fallback
    matches = list(image_dir.glob(f"{stem}.*"))
    return matches[0] if matches else None


def run_batch(image_dir: Path, json_dir: Path, output_dir: Path) -> None:
    json_files = sorted(json_dir.glob("*.json"))
    if not json_files:
        print(f"No .json files found in {json_dir}")
        return

    ok, missing_image, failed = 0, [], []
    for json_path in json_files:
        stem = json_path.stem
        image_path = find_image_for_stem(image_dir, stem)
        if image_path is None:
            missing_image.append(stem)
            continue
        output_path = output_dir / f"{stem}_bbox.jpg"
        try:
            boxes = load_boxes(None, str(json_path))
            draw_boxes(str(image_path), boxes, str(output_path))
            print(f"wrote {output_path} boxes={len(boxes)}")
            ok += 1
        except Exception as exc:  # keep going on per-file errors
            failed.append((stem, str(exc)))

    print(f"\nDone. success={ok} missing_image={len(missing_image)} failed={len(failed)}")
    if missing_image:
        print("Missing images for:", ", ".join(missing_image))
    if failed:
        for stem, err in failed:
            print(f"  FAILED {stem}: {err}")


def main() -> int:
    args = parse_args()

    image_path = Path(args.image)
    json_path = Path(args.json) if args.json else None

    is_batch = image_path.is_dir() or (json_path is not None and json_path.is_dir())

    if is_batch:
        if not image_path.is_dir():
            raise ValueError("--image must be a directory when running in batch mode")
        if json_path is None or not json_path.is_dir():
            raise ValueError("--json must be a directory when running in batch mode")
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        run_batch(image_path, json_path, output_dir)
        return 0

    # Single-file mode (original behavior)
    boxes = load_boxes(args.txt, args.json, args.classes)
    draw_boxes(args.image, boxes, args.output)
    print(f"wrote {args.output} boxes={len(boxes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
