from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
from pathlib import Path
import tempfile
import time
import uuid
from types import MethodType
from typing import Protocol

import numpy as np
from PIL import Image

from sam3_labeler.annotation_export import Detection
from sam3_labeler.config import Settings, get_settings


class Sam3Adapter(Protocol):
    def predict(
        self,
        image: Image.Image,
        prompts: list[str],
        threshold: float,
        mask_threshold: float,
    ) -> list[Detection]:
        ...


@dataclass
class MockSam3Adapter:
    """Deterministic local adapter for tests and non-GPU development."""

    def predict(
        self,
        image: Image.Image,
        prompts: list[str],
        threshold: float,
        mask_threshold: float,
    ) -> list[Detection]:
        width, height = image.size
        detections: list[Detection] = []
        for index, prompt in enumerate(prompts):
            margin_x = max(1, width // (6 + index))
            margin_y = max(1, height // (6 + index))
            x1 = min(width - 1, margin_x)
            y1 = min(height - 1, margin_y)
            x2 = max(x1 + 1, width - margin_x)
            y2 = max(y1 + 1, height - margin_y)
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[y1:y2, x1:x2] = 1
            detections.append(
                Detection(
                    prompt=prompt,
                    mask=mask,
                    box_xyxy=[float(x1), float(y1), float(x2), float(y2)],
                    score=max(threshold, 0.99 - index * 0.01),
                )
            )
        return detections


class TransformersSam3Adapter:
    def __init__(self, settings: Settings) -> None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.device = settings.device if torch.cuda.is_available() else "cpu"
        kwargs = {"token": settings.hf_token} if settings.hf_token else {}
        model_id = settings.resolved_model_id
        self.model = Sam3Model.from_pretrained(model_id, **kwargs).to(self.device)
        self.processor = Sam3Processor.from_pretrained(model_id, **kwargs)
        self.model.eval()

    def predict(
        self,
        image: Image.Image,
        prompts: list[str],
        threshold: float,
        mask_threshold: float,
    ) -> list[Detection]:
        detections: list[Detection] = []
        image = image.convert("RGB")
        for prompt in prompts:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                outputs = self.model(**inputs)
            results = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]
            masks = results.get("masks", [])
            boxes = results.get("boxes", [])
            scores = results.get("scores", [])
            for mask, box, score in zip(masks, boxes, scores, strict=False):
                detections.append(
                    Detection(
                        prompt=prompt,
                        mask=mask.detach().cpu().numpy().astype(np.uint8),
                        box_xyxy=[float(value) for value in box.detach().cpu().tolist()],
                        score=float(score.detach().cpu().item()),
                    )
                )
        return detections


class OfficialSam3Adapter:
    def __init__(self, settings: Settings) -> None:
        import torch

        self.torch = torch
        self.version = _official_version(settings.sam3_model_version)
        self.device_type = "cuda" if torch.cuda.is_available() else "cpu"

        if self.version == "sam3.1":
            from sam3 import build_sam3_predictor

            predictor_kwargs = {}
            if settings.sam3_max_num_objects > 0:
                predictor_kwargs["max_num_objects"] = settings.sam3_max_num_objects
            self.predictor = build_sam3_predictor(
                version="sam3.1",
                compile=False,
                warm_up=False,
                async_loading_frames=False,
                use_fa3=False,
                **predictor_kwargs,
            )
            _patch_multiplex_start_session(self.predictor)
            self.model = None
            self.processor = None
            return

        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.model = build_sam3_image_model()
        self.processor = Sam3Processor(self.model)
        self.predictor = None

    def predict(
        self,
        image: Image.Image,
        prompts: list[str],
        threshold: float,
        mask_threshold: float,
    ) -> list[Detection]:
        if self.version == "sam3.1":
            return self._predict_multiplex_image(image, prompts, threshold, mask_threshold)

        inference_state = self.processor.set_image(image.convert("RGB"))
        detections: list[Detection] = []
        for prompt in prompts:
            output = self.processor.set_text_prompt(state=inference_state, prompt=prompt)
            masks = output.get("masks", [])
            boxes = output.get("boxes", [])
            scores = output.get("scores", [])
            for mask, box, score in zip(masks, boxes, scores, strict=False):
                score_value = float(score.item() if hasattr(score, "item") else score)
                if score_value < threshold:
                    continue
                if hasattr(mask, "detach"):
                    mask_array = mask.detach().cpu().numpy()
                else:
                    mask_array = np.asarray(mask)
                mask_array = (mask_array > mask_threshold).astype(np.uint8)
                box_values = box.detach().cpu().tolist() if hasattr(box, "detach") else list(box)
                detections.append(
                    Detection(
                        prompt=prompt,
                        mask=mask_array,
                        box_xyxy=[float(value) for value in box_values],
                        score=score_value,
                    )
                )
        return detections

    def _predict_multiplex_image(
        self,
        image: Image.Image,
        prompts: list[str],
        threshold: float,
        mask_threshold: float,
    ) -> list[Detection]:
        detections: list[Detection] = []
        rgb_image = image.convert("RGB")

        with tempfile.TemporaryDirectory(prefix="sam3p1_image_") as frame_dir:
            frame_path = Path(frame_dir) / "00000.jpg"
            rgb_image.save(frame_path, format="JPEG", quality=95)

            for prompt in prompts:
                response = self.predictor.handle_request(
                    {"type": "start_session", "resource_path": frame_dir}
                )
                session_id = response["session_id"]
                try:
                    with self.torch.no_grad(), self._autocast_context():
                        prompt_response = self.predictor.handle_request(
                            {
                                "type": "add_prompt",
                                "session_id": session_id,
                                "frame_index": 0,
                                "text": prompt,
                            }
                        )
                        outputs = prompt_response.get("outputs") or self._first_frame_outputs(session_id)
                    detections.extend(_detections_from_official_outputs(prompt, outputs, threshold, mask_threshold))
                finally:
                    self.predictor.handle_request({"type": "close_session", "session_id": session_id})

        return detections

    def _first_frame_outputs(self, session_id: str) -> dict:
        for response in self.predictor.handle_stream_request(
            {"type": "propagate_in_video", "session_id": session_id}
        ):
            if response.get("frame_index") == 0:
                return response.get("outputs") or {}
        return {}

    def _autocast_context(self):
        if self.device_type != "cuda":
            return nullcontext()
        return self.torch.autocast(device_type="cuda", dtype=self.torch.bfloat16)


def _official_version(version: str) -> str:
    normalized = version.strip().lower()
    if normalized in {"3.1", "sam3.1", "sam31"}:
        return "sam3.1"
    return "sam3"


def _patch_multiplex_start_session(predictor: object) -> None:
    def start_session(
        self: object,
        resource_path: str,
        session_id: str | None = None,
        offload_video_to_cpu: bool = False,
        offload_state_to_cpu: bool = False,
    ) -> dict:
        init_kwargs = {
            "resource_path": resource_path,
            "offload_video_to_cpu": offload_video_to_cpu,
        }
        if hasattr(self, "async_loading_frames"):
            init_kwargs["async_loading_frames"] = self.async_loading_frames
        if hasattr(self, "video_loader_type"):
            init_kwargs["video_loader_type"] = self.video_loader_type

        inference_state = self.model.init_state(**init_kwargs)
        session_id = session_id or str(uuid.uuid4())
        self._all_inference_states[session_id] = {
            "state": inference_state,
            "session_id": session_id,
            "start_time": time.time(),
            "last_use_time": time.time(),
        }
        return {"session_id": session_id}

    predictor.start_session = MethodType(start_session, predictor)


def _detections_from_official_outputs(
    prompt: str,
    outputs: dict,
    threshold: float,
    mask_threshold: float,
) -> list[Detection]:
    masks = outputs.get("out_binary_masks")
    if masks is None:
        masks = outputs.get("masks", [])
    scores = _first_present(outputs, ("scores", "out_scores", "out_obj_scores"), [])
    detections: list[Detection] = []

    for index, mask in enumerate(_to_numpy_list(masks)):
        mask_array = np.asarray(mask)
        if mask_array.ndim == 3:
            mask_array = mask_array[0]
        mask_array = (mask_array > mask_threshold).astype(np.uint8)
        if not mask_array.any():
            continue

        score = _score_at(scores, index)
        if score < threshold:
            continue

        detections.append(
            Detection(
                prompt=prompt,
                mask=mask_array,
                box_xyxy=_box_from_mask(mask_array),
                score=score,
            )
        )
    return detections


def _to_numpy_list(value: object) -> list[np.ndarray]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()
    value = np.asarray(value)
    if value.size == 0:
        return []
    if value.ndim == 2:
        return [value]
    return [value[index] for index in range(value.shape[0])]


def _first_present(payload: dict, keys: tuple[str, ...], default: object) -> object:
    for key in keys:
        value = payload.get(key)
        if value is not None:
            return value
    return default


def _score_at(scores: object, index: int) -> float:
    if scores is None or len(scores) == 0:
        return 1.0
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().numpy()
    elif hasattr(scores, "cpu") and hasattr(scores, "numpy"):
        scores = scores.cpu().numpy()
    try:
        score = scores[index]
    except (IndexError, TypeError):
        return 1.0
    if hasattr(score, "item"):
        return float(score.item())
    return float(score)


def _box_from_mask(mask: np.ndarray) -> list[float]:
    ys, xs = np.where(mask.astype(bool))
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def create_sam3_adapter(settings: Settings | None = None) -> Sam3Adapter:
    settings = settings or get_settings()
    backend = settings.sam3_backend.lower()
    if backend == "transformers":
        return TransformersSam3Adapter(settings)
    if backend == "official":
        return OfficialSam3Adapter(settings)
    return MockSam3Adapter()
