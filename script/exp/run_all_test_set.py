import argparse
import subprocess
import sys
from pathlib import Path


TASKS = (
    ("attribute", Path("data_demo/test_set/attribute.json")),
    ("language_grounding", Path("data_demo/test_set/language.json")),
    ("quantity_count", Path("data_demo/test_set/quantity.json")),
    ("disambiguation", Path("data_demo/test_set/disambiguation.json")),
    ("spatial", Path("data_demo/test_set/spatial.json")),
)


def latest_predictions(output_dir: Path, model: str, data_json: Path) -> Path:
    directory = output_dir / model / "data_demo" / data_json.stem
    return sorted(directory.glob("*/predictions.jsonl"))[-1]


def optional(command: list[str], flag: str, value: object) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
    args = parse_args()
    for task, data_json in TASKS:
        command = [
            sys.executable,
            "-m",
            "script.exp.run_benchmark",
            "--task",
            task,
            "--data-json",
            str(data_json),
            "--model",
            args.model,
            "--model-path",
            str(args.model_path),
            "--output-dir",
            str(args.output_dir),
            "--limit",
            str(args.limit),
            "--max-new-tokens",
            str(args.max_new_tokens),
        ]
        optional(command, "--adapter-path", args.adapter_path)
        optional(command, "--temperature", args.temperature)
        optional(command, "--top-k", args.top_k)
        optional(command, "--top-p", args.top_p)
        optional(command, "--image-detail", args.image_detail)
        if args.cot_prompt:
            command.append("--cot-prompt")
        if args.validate_data:
            command.append("--validate-data")
        print(" ".join(command), flush=True)
        subprocess.run(command, check=True)

        if not args.validate_data:
            predictions = latest_predictions(args.output_dir, args.model, data_json)
            evaluation = [
                sys.executable,
                "-m",
                "script.eval.evaluate",
                "--predictions",
                str(predictions),
                "--task-json",
                str(data_json),
            ]
            print(" ".join(evaluation), flush=True)
            subprocess.run(evaluation, check=True)


if __name__ == "__main__":
    main()
