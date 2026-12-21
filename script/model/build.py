"""Build model runners."""

from __future__ import annotations

from pathlib import Path

import json


def build_model(model_path: Path, adapter_path: Path | None = None, image_detail: str | None = None):
    model_spec = str(model_path)
    if model_spec.startswith("openai:"):
        from . import openai_api

        return openai_api.build(model_spec.removeprefix("openai:"), image_detail)
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    model_type = config["model_type"]
    if model_type in ("qwen3_vl", "qwen3_vl_moe", "qwen3_vl_8b", "qwen3_vl_30b", "qwen3_5"):
        from . import qwen3_vl

        return qwen3_vl.build(model_path, adapter_path)
    if model_type == "gemma4_unified":
        from . import gemma

        return gemma.build(model_path)
    if model_type == "internvl_chat":
        from . import internvl

        return internvl.build(model_path)
    if model_type == "glm4v":
        from . import glm4v

        return glm4v.build(model_path)
    if model_type in ("kosmos-2", "kosmos_2"):
        from . import kosmos2

        return kosmos2.build(model_path)
    if model_type in ("grounding-dino", "mm-grounding-dino"):
        from . import grounding_dino

        return grounding_dino.build(model_path)
