"""OpenAI API image-text runner."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import ClassVar

from openai import OpenAI


def image_to_data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@dataclass
class OpenAIAPIRunner:
    model_family: ClassVar[str] = "openai"

    model_name: str
    image_detail: str | None
    client: OpenAI

    @classmethod
    def from_model_name(cls, model_name: str, image_detail: str | None = None):
        return cls(model_name=model_name, image_detail=image_detail, client=OpenAI())

    def image_input(self, image) -> dict:
        item = {"type": "input_image", "image_url": image_to_data_url(image)}
        if self.image_detail is not None:
            item["detail"] = self.image_detail
        return item

    def generate(
        self, image, prompt: str, max_new_tokens: int = 256, **_: object
    ) -> str:
        content = [
            self.image_input(image),
            {"type": "input_text", "text": prompt},
        ]
        response = self.client.responses.create(
            model=self.model_name,
            input=[{"role": "user", "content": content}],
            reasoning={"effort": "medium"},
            max_output_tokens=max_new_tokens,
        )
        return response.output_text


def build(model_name: str, image_detail: str | None = None) -> OpenAIAPIRunner:
    return OpenAIAPIRunner.from_model_name(model_name, image_detail)
