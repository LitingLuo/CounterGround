"""Qwen Transformers image-text runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass
class Qwen3VLRunner:
    model_family: ClassVar[str] = "qwen"

    model_path: Path
    processor: object
    model: object

    @classmethod
    def from_pretrained(cls, model_path: Path, adapter_path: Path | None = None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
        if adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return cls(model_path=model_path, processor=processor, model=model)

    def generate(
        self,
        image,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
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
        generate_args = {"max_new_tokens": max_new_tokens}
        if temperature is not None:
            generate_args["temperature"] = temperature
        if top_k is not None:
            generate_args["top_k"] = top_k
        if top_p is not None:
            generate_args["top_p"] = top_p
        if temperature is not None or top_k is not None or top_p is not None:
            generate_args["do_sample"] = True
        generated_ids = self.model.generate(**inputs, **generate_args)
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


def build(model_path: Path, adapter_path: Path | None = None) -> Qwen3VLRunner:
    return Qwen3VLRunner.from_pretrained(model_path, adapter_path)
