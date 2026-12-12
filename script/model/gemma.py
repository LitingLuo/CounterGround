"""Gemma Transformers image-text runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass
class GemmaRunner:
    model_family: ClassVar[str] = "gemma"

    model_path: Path
    processor: object
    model: object

    @classmethod
    def from_pretrained(cls, model_path: Path):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype="auto",
            device_map="auto",
            trust_remote_code=True,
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
        )
        inputs = inputs.to(self.model.device)
        generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        input_ids = inputs.get("input_ids")
        if input_ids is not None:
            generated_ids = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(input_ids, generated_ids)
            ]
        output = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output[0] if output else ""


def build(model_path: Path) -> GemmaRunner:
    return GemmaRunner.from_pretrained(model_path)
