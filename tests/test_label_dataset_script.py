import importlib.util
from pathlib import Path


def load_label_dataset_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "label_dataset.py"
    spec = importlib.util.spec_from_file_location("label_dataset_script", script_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_write_outputs_merges_prompts_to_single_car_class(tmp_path: Path) -> None:
    module = load_label_dataset_module()
    annotation = {
        "images": [{"id": "img1"}],
        "categories": [{"id": 1, "name": "truck"}, {"id": 2, "name": "van"}],
        "annotations": [
            {"id": 1, "category_id": 1, "prompt": "truck", "bbox_xyxy": [1, 2, 3, 4]},
            {"id": 2, "category_id": 2, "prompt": "van", "bbox": [10, 20, 5, 6]},
        ],
    }

    json_path = tmp_path / "json" / "img1.json"
    txt_path = tmp_path / "bbox_txt" / "img1.txt"

    box_count = module.write_outputs(annotation, json_path, txt_path, "car")

    assert box_count == 2
    assert '"categories": [\n    {\n      "id": 1,\n      "name": "car"\n    }\n  ]' in json_path.read_text()
    assert '"category_id": 1' in json_path.read_text()
    assert '"prompt": "car"' in json_path.read_text()
    assert txt_path.read_text() == "1 2 3 4\n10 20 15 26\n"
