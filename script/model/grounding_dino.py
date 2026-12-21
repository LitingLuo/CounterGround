"""Grounding DINO Transformers runner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


BOX_THRESHOLD = 0.4
TEXT_THRESHOLD = 0.3


@dataclass
class GroundingDinoRunner:
    model_family: ClassVar[str] = "grounding_dino"

    model_path: Path
    model_type: str
    processor: object
    model: object
    device: str

    @classmethod
    def from_pretrained(cls, model_path: Path):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        model_type = config["model_type"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(model_path)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_path).to(device)
        model.eval()
        return cls(
            model_path=model_path,
            model_type=model_type,
            processor=processor,
            model=model,
            device=device,
        )

    def generate(
        self, image, prompt: str, max_new_tokens: int = 256, **_: object
    ) -> str:
        import torch

        phrase = grounding_phrase(prompt)
        inputs = self.inputs(image, phrase)
        inputs = inputs.to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.post_process(outputs, inputs, image)
        boxes = select_boxes(results, image.width, image.height)
        return json.dumps(boxes, separators=(",", ":"))

    def inputs(self, image, phrase: str):
        return self.processor(images=image, text=phrase, return_tensors="pt")

    def post_process(self, outputs, inputs, image):
        target_sizes = [(image.height, image.width)]
        if self.model_type == "mm-grounding-dino":
            return self.processor.post_process_grounded_object_detection(
                outputs,
                threshold=BOX_THRESHOLD,
                target_sizes=target_sizes,
            )[0]
        return self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=target_sizes,
        )[0]


def grounding_phrase(prompt: str) -> str:
    for line in reversed(prompt.splitlines()):
        if line.startswith("Question:"):
            phrase = line.removeprefix("Question:").strip().lower()
            return phrase if phrase.endswith(".") else phrase + "."
    phrase = prompt.strip().lower()
    return phrase if phrase.endswith(".") else phrase + "."


def select_boxes(results: dict, width: int, height: int) -> list[list[int]]:
    boxes = results.get("boxes", [])
    selected = [pixel_xyxy_to_1000(box, width, height) for box in boxes]
    return sorted(selected, key=lambda box: box[0])


def pixel_xyxy_to_1000(box: object, width: int, height: int) -> list[int]:
    values = box.tolist() if hasattr(box, "tolist") else box
    x1, y1, x2, y2 = values[:4]
    return [
        round(float(x1) * 1000 / width),
        round(float(y1) * 1000 / height),
        round(float(x2) * 1000 / width),
        round(float(y2) * 1000 / height),
    ]


def build(model_path: Path) -> GroundingDinoRunner:
    return GroundingDinoRunner.from_pretrained(model_path)
