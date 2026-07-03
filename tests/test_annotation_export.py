import numpy as np

from sam3_labeler.annotation_export import Detection, binary_mask_to_rle, detections_to_coco, rle_to_binary_mask


def test_rle_roundtrip() -> None:
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[1:3, 2:4] = 1

    rle = binary_mask_to_rle(mask)

    assert rle["size"] == [4, 5]
    assert np.array_equal(rle_to_binary_mask(rle), mask)


def test_detections_to_coco_empty() -> None:
    coco = detections_to_coco(image_id="img1", width=10, height=8, detections=[])

    assert coco["images"] == [{"id": "img1", "width": 10, "height": 8}]
    assert coco["categories"] == []
    assert coco["annotations"] == []


def test_detections_to_coco_bbox_and_category() -> None:
    mask = np.ones((3, 4), dtype=np.uint8)
    detection = Detection(prompt="helmet", mask=mask, box_xyxy=[1.0, 2.0, 3.0, 5.0], score=0.9)

    coco = detections_to_coco(image_id="img1", width=4, height=3, detections=[detection])

    assert coco["categories"] == [{"id": 1, "name": "helmet"}]
    assert coco["annotations"][0]["bbox"] == [1.0, 2.0, 2.0, 3.0]
    assert coco["annotations"][0]["bbox_xyxy"] == [1.0, 2.0, 3.0, 5.0]

