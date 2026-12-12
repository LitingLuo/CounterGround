"""GLM-4V Transformers runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass
class GLM4VRunner:
    model_family: ClassVar[str] = "qwen"

    model_path: Path
    processor: object
    model: object

    @classmethod
    def from_pretrained(cls, model_path: Path):
        import torch
        from transformers import AutoProcessor, Glm4vForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
        model = Glm4vForConditionalGeneration.from_pretrained(
            pretrained_model_name_or_path=model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return cls(model_path=model_path, processor=processor, model=model)

    def generate(
        self, image, prompt: str, max_new_tokens: int = 256, **_: object
    ) -> str:
        content = [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        input_length = inputs["input_ids"].shape[1]
        return self.processor.decode(
            generated_ids[0][input_length:],
            skip_special_tokens=False,
        )


def build(model_path: Path) -> GLM4VRunner:
    return GLM4VRunner.from_pretrained(model_path)
