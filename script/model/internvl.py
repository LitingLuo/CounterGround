"""InternVL Transformers runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class InternVLRunner:
    model_family: ClassVar[str] = "qwen"

    model_path: Path
    tokenizer: object
    model: object

    @classmethod
    def from_pretrained(cls, model_path: Path):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.modeling_utils import PreTrainedModel

        def get_all_tied_weights_keys(self):
            return self.__dict__.get("all_tied_weights_keys", {key: key for key in getattr(self, "_tied_weights_keys", []) or []})

        def set_all_tied_weights_keys(self, value):
            self.__dict__["all_tied_weights_keys"] = value

        PreTrainedModel.all_tied_weights_keys = property(get_all_tied_weights_keys, set_all_tied_weights_keys)

        model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            use_flash_attn=False,
            trust_remote_code=True,
        )
        model = model.eval().cuda()
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return cls(model_path=model_path, tokenizer=tokenizer, model=model)

    def generate(
        self, image, prompt: str, max_new_tokens: int = 256, **_: object
    ) -> str:
        import torch

        pixel_values = load_image_pixels(image).to(torch.bfloat16).to(self.model.device)
        generation_config = {"max_new_tokens": max_new_tokens, "do_sample": False}
        return self.model.chat(
            self.tokenizer,
            pixel_values,
            "<image>\n" + prompt,
            generation_config,
        )


def find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: list[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    best_ratio = (1, 1)
    best_ratio_diff = float("inf")
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio = ratio
            best_ratio_diff = ratio_diff
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(
    image,
    min_num: int = 1,
    max_num: int = 12,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> list:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = [
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    ]
    target_ratios = sorted(set(target_ratios), key=lambda ratio: ratio[0] * ratio[1])
    target_ratio = find_closest_aspect_ratio(
        aspect_ratio,
        target_ratios,
        orig_width,
        orig_height,
        image_size,
    )
    target_width = image_size * target_ratio[0]
    target_height = image_size * target_ratio[1]
    resized_image = image.resize((target_width, target_height))
    processed_images = []
    blocks = target_ratio[0] * target_ratio[1]
    for index in range(blocks):
        box = (
            (index % (target_width // image_size)) * image_size,
            (index // (target_width // image_size)) * image_size,
            ((index % (target_width // image_size)) + 1) * image_size,
            ((index // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_image.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def load_image_pixels(image, input_size: int = 448, max_num: int = 12):
    import numpy as np
    import torch

    images = dynamic_preprocess(image, image_size=input_size, max_num=max_num)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    pixel_values = []
    for tile in images:
        array = np.asarray(tile.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        pixel_values.append((tensor - mean) / std)
    return torch.stack(pixel_values)


def build(model_path: Path) -> InternVLRunner:
    return InternVLRunner.from_pretrained(model_path)
