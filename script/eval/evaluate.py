import argparse
import json
from pathlib import Path

from .bbox import match_at_threshold, one_to_one_metrics, parse_predicted_boxes


POSITIVE_VARIANTS = {
    "attribute": "positive_original_img",
    "language_grounding": "positive English",
    "quantity_count": "smaller",
    "disambiguation": "easy",
    "spatial": "easy",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def empty_counts() -> dict:
    return {
        "total": 0,
        "correct": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
    }


def add_result(counts: dict, correct: bool, metrics: dict) -> None:
    counts["total"] += 1
    counts["correct"] += int(correct)
    counts["tp"] += metrics["tp"]
    counts["fp"] += metrics["fp"]
    counts["fn"] += metrics["fn"]


def finish_counts(counts: dict) -> None:
    counts["accuracy"] = counts["correct"] / counts["total"] if counts["total"] else None
    counts["precision"] = (
        counts["tp"] / (counts["tp"] + counts["fp"])
        if counts["tp"] + counts["fp"]
        else None
    )
    counts["recall"] = (
        counts["tp"] / (counts["tp"] + counts["fn"])
        if counts["tp"] + counts["fn"]
        else None
    )
    if counts["precision"] is not None and counts["recall"] is not None:
        total = counts["precision"] + counts["recall"]
        counts["f1"] = (
            2 * counts["precision"] * counts["recall"] / total
            if total
            else 0.0
        )


def family_id(row: dict) -> str:
    case_id = row["case_id"]
    task = row["task"]
    if task == "attribute":
        return "_".join(case_id.split("_")[:2])
    if task == "quantity_count":
        return "_".join(case_id.split("_")[:4])
    if task == "disambiguation":
        return "_".join(case_id.split("_")[:2])
    if task == "spatial":
        return "_".join(case_id.split("_")[:3])
    if task == "language_grounding":
        return row["image_path"]
    return case_id


def add_family_result(result: dict, family_correct: dict[str, bool]) -> None:
    result["family_total"] = len(family_correct)
    result["family_correct"] = sum(family_correct.values())
    result["family_accuracy"] = (
        result["family_correct"] / result["family_total"]
        if result["family_total"]
        else None
    )


def evaluate_at_threshold(rows: list[dict], threshold: float) -> dict:
    result = {
        "overall": empty_counts(),
        "positive": empty_counts(),
        "negative": empty_counts(),
        "by_variant": {},
    }
    family_correct = {}
    for row in rows:
        predicted = parse_predicted_boxes(row["parsed_response"]["bboxes"])
        expected = row["ground_truth"]["answer_bboxes"]
        width, height = row["width"], row["height"]
        correct = match_at_threshold(predicted, expected, threshold, width, height)
        metrics = one_to_one_metrics(predicted, expected, threshold, width, height)
        variant = row["variant"]
        label = (
            "positive"
            if variant == POSITIVE_VARIANTS[row["task"]]
            else "negative"
        )
        if variant not in result["by_variant"]:
            result["by_variant"][variant] = empty_counts()
        add_result(result["overall"], correct, metrics)
        add_result(result[label], correct, metrics)
        add_result(result["by_variant"][variant], correct, metrics)
        family = family_id(row)
        family_correct[family] = family_correct.get(family, True) and correct

    finish_counts(result["overall"])
    finish_counts(result["positive"])
    finish_counts(result["negative"])
    for counts in result["by_variant"].values():
        finish_counts(counts)
    add_family_result(result, family_correct)
    return result


def evaluate(rows: list[dict]) -> dict:
    return {
        "iou_0_3": evaluate_at_threshold(rows, 0.3),
        "iou_0_5": evaluate_at_threshold(rows, 0.5),
    }


def format_value(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.2f}%"


def format_counts(label: str, counts: dict) -> str:
    return (
        f"{label}: total={counts['total']} correct={counts['correct']} "
        f"accuracy={format_value(counts['accuracy'])} "
        f"precision={format_value(counts['precision'])} "
        f"recall={format_value(counts['recall'])} "
        f"f1={format_value(counts['f1'])}"
    )


def format_log(summary: dict) -> str:
    lines = []
    for key, title in (("iou_0_3", "IoU 0.3"), ("iou_0_5", "IoU 0.5")):
        section = summary[key]
        lines.append(f"[{title}]")
        lines.append(format_counts("Overall", section["overall"]))
        lines.append(format_counts("Positive", section["positive"]))
        lines.append(format_counts("Negative", section["negative"]))
        lines.append(
            "Family: total={total} correct={correct} accuracy={accuracy}".format(
                total=section["family_total"],
                correct=section["family_correct"],
                accuracy=format_value(section["family_accuracy"]),
            )
        )
        for variant in sorted(section["by_variant"]):
            lines.append(
                "  " + format_counts(variant, section["by_variant"][variant])
            )
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--task-json", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--log-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.predictions)
    case_ids = {row["case_id"] for row in json.loads(args.task_json.read_text())}
    assert all(row["case_id"] in case_ids for row in rows)
    summary = evaluate(rows)
    output = args.output or args.predictions.with_name("eval_summary.json")
    log_output = args.log_output or args.predictions.with_name("eval.log")
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    log_output.write_text(format_log(summary))
    print(f"wrote eval summary to {output}")
    print(f"wrote eval log to {log_output}")


if __name__ == "__main__":
    main()
