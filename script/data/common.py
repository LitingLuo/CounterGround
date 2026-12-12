import json
from pathlib import Path

from PIL import Image


def load_task(task: str, path: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    assert all(row["task"] == task for row in rows)
    data_root = path.resolve().parents[1]
    samples = []
    for row in rows:
        sample = dict(row)
        sample["image_path"] = str(data_root / row["image_path"])
        samples.append(sample)
    return samples


def load_image(sample: dict):
    return Image.open(sample["image_path"]).convert("RGB")


def image_size(sample: dict) -> tuple[int, int]:
    return Image.open(sample["image_path"]).size
