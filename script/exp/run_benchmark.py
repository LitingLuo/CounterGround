import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from ..data.common import image_size, load_image, load_task
from ..eval.bbox import parse_predicted_boxes
from ..model.build import build_model
from .prompts import make_prompt


TASKS = (
    "attribute",
    "language_grounding",
    "quantity_count",
    "disambiguation",
    "spatial",
)


def answer_block(text: str) -> str:
    start = text.find("<answer>")
    end = text.find("</answer>")
    if start >= 0 and end > start:
        return text[start + len("<answer>"):end]
    return text


def gemma_response_body(text: str) -> str:
    """Normalize common Gemma wrappers before bounding-box extraction."""
    body = answer_block(text).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", body, flags=re.IGNORECASE | re.DOTALL)
    return fenced.group(1).strip() if fenced else body


def parse_response(text: str, model_family: str) -> dict:
    body = gemma_response_body(text) if model_family == "gemma" else answer_block(text)
    boxes = parse_predicted_boxes(body)
    if model_family == "kosmos2":
        boxes = [
            [round(float(value) * 1000) for value in box]
            for box in boxes
        ]
    return {"bboxes": boxes}


def prediction_path(output_dir: Path, model: str, data_json: Path) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return (
        output_dir
        / model
        / "data_demo"
        / data_json.stem
        / timestamp
        / "predictions.jsonl"
    )


def run(args: argparse.Namespace) -> Path | None:
    samples = load_task(args.task, args.data_json)
    if args.limit:
        samples = samples[:args.limit]
    if args.validate_data:
        print(f"loaded {len(samples)} samples for {args.task}")
        if samples:
            print(f"first image size: {image_size(samples[0])}")
        return None

    model = build_model(args.model_path, args.adapter_path, args.image_detail)
    output = prediction_path(args.output_dir, args.model, args.data_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for sample in tqdm(samples, desc=f"{args.model}/{args.task}"):
            prompt = make_prompt(sample, model.model_family, args.cot_prompt)
            raw = model.generate(
                load_image(sample),
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
            row = {
                "case_id": sample["case_id"],
                "task": sample["task"],
                "variant": sample["variant"],
                "width": sample["width"],
                "height": sample["height"],
                "model": args.model,
                "query": sample["query"],
                "image_path": sample["image_path"],
                "ground_truth": {"answer_bboxes": sample["answer_bboxes"]},
                "raw_response": raw,
                "parsed_response": parse_response(raw, model.model_family),
            }
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"wrote predictions to {output}")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--image-detail")
    parser.add_argument("--cot-prompt", action="store_true")
    parser.add_argument("--validate-data", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
