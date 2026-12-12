"""Kosmos-2 Transformers runner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass
class Kosmos2Runner:
    model_family: ClassVar[str] = "kosmos2"

    model_path: Path
    processor: object
    model: object

    @classmethod
    def from_pretrained(cls, model_path: Path):
        from transformers import AutoProcessor, Kosmos2ForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_path)
        model = Kosmos2ForConditionalGeneration.from_pretrained(model_path, device_map="auto")
        model.eval()
        return cls(model_path=model_path, processor=processor, model=model)

    def generate(
        self, image, prompt: str, max_new_tokens: int = 256, **_: object
    ) -> str:
        grounding_prompt = f"<grounding><phrase> {question_text(prompt)}</phrase>"
        inputs = self.processor(text=grounding_prompt, images=image, return_tensors="pt")
        inputs = inputs.to(self.model.device)
        generated_ids = self.model.generate(
            pixel_values=inputs["pixel_values"],
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_embeds=None,
            image_embeds_position_mask=inputs["image_embeds_position_mask"],
            use_cache=True,
            max_new_tokens=max_new_tokens,
        )
        generated_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        _, entities = self.processor.post_process_generation(generated_text)
        boxes = []
        for entity in entities:
            for box in entity[2]:
                boxes.append(list(box[:4]))
        return json.dumps(boxes, separators=(",", ":"))


def question_text(prompt: str) -> str:
    for line in reversed(prompt.splitlines()):
        if line.startswith("Question:"):
            return line.removeprefix("Question:").strip()
    return prompt.strip()


def build(model_path: Path) -> Kosmos2Runner:
    return Kosmos2Runner.from_pretrained(model_path)
