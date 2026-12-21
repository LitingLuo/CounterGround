import re


BOX_KEYS = ("bboxes", "bbox_2d", "box_2d", "bbox")
NUMBER = r"-?\d+(?:\.\d+)?"


def parse_number(value: str) -> int | float:
    return float(value) if "." in value else int(value)


def numeric_box(value: object) -> list[float] | None:
    if (
        isinstance(value, list)
        and len(value) >= 4
        and all(isinstance(item, (int, float)) for item in value[:4])
    ):
        return value[:4]
    return None


def parse_text_boxes(text: str) -> list[list[float]]:
    pattern = (
        rf"\[\s*({NUMBER})\s*,\s*({NUMBER})\s*,\s*"
        rf"({NUMBER})\s*,\s*({NUMBER})\s*\]"
    )
    return [
        [parse_number(value) for value in match]
        for match in re.findall(pattern, text)
    ]


def parse_predicted_boxes(value: object) -> list[list[float]]:
    if value in (None, []):
        return []
    if isinstance(value, str):
        return parse_text_boxes(value)
    if isinstance(value, dict):
        for key in BOX_KEYS:
            if key in value:
                return parse_predicted_boxes(value[key])
        return []
    if isinstance(value, list) and all(
        isinstance(item, (int, float)) for item in value
    ):
        if len(value) % 4:
            return []
        return [value[index:index + 4] for index in range(0, len(value), 4)]
    if not isinstance(value, list):
        return []
    boxes = []
    for item in value:
        box = numeric_box(item)
        if box is not None:
            boxes.append(box)
        elif isinstance(item, dict):
            boxes.extend(parse_predicted_boxes(item))
    return boxes


def normalized_xyxy_to_pixel_xywh(
    box: list[float], width: int | float, height: int | float
) -> list[float]:
    x1, y1, x2, y2 = box
    return [
        float(x1) * width / 1000,
        float(y1) * height / 1000,
        (float(x2) - float(x1)) * width / 1000,
        (float(y2) - float(y1)) * height / 1000,
    ]


def pixel_predicted_boxes(
    boxes: object, width: int | float, height: int | float
) -> list[list[float]]:
    return [
        normalized_xyxy_to_pixel_xywh(box, width, height)
        for box in parse_predicted_boxes(boxes)
    ]


def area(box: list[float]) -> float:
    return max(0.0, float(box[2])) * max(0.0, float(box[3]))


def iou(first: list[float], second: list[float]) -> float:
    ax1, ay1 = float(first[0]), float(first[1])
    ax2, ay2 = ax1 + float(first[2]), ay1 + float(first[3])
    bx1, by1 = float(second[0]), float(second[1])
    bx2, by2 = bx1 + float(second[2]), by1 + float(second[3])
    intersection = (
        max(0.0, min(ax2, bx2) - max(ax1, bx1))
        * max(0.0, min(ay2, by2) - max(ay1, by1))
    )
    union = area(first) + area(second) - intersection
    return intersection / union if union else 0.0


def f1_score(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision == 0 and recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def one_to_one_metrics(
    predicted: object,
    expected: list[list[float]] | None,
    threshold: float,
    width: int | float,
    height: int | float,
) -> dict:
    predicted_boxes = pixel_predicted_boxes(predicted, width, height)
    expected_boxes = expected or []
    pairs = []
    for predicted_index, predicted_box in enumerate(predicted_boxes):
        for expected_index, expected_box in enumerate(expected_boxes):
            value = iou(predicted_box, expected_box)
            if value >= threshold:
                pairs.append((value, predicted_index, expected_index))

    used_predicted = set()
    used_expected = set()
    for _, predicted_index, expected_index in sorted(pairs, reverse=True):
        if predicted_index not in used_predicted and expected_index not in used_expected:
            used_predicted.add(predicted_index)
            used_expected.add(expected_index)

    true_positive = len(used_predicted)
    false_positive = len(predicted_boxes) - true_positive
    false_negative = len(expected_boxes) - true_positive
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else None
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else None
    )
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
    }


def match_at_threshold(
    predicted: object,
    expected: list[list[float]] | None,
    threshold: float,
    width: int | float,
    height: int | float,
) -> bool:
    predicted_boxes = pixel_predicted_boxes(predicted, width, height)
    expected_boxes = expected or []
    if len(predicted_boxes) != len(expected_boxes):
        return False
    return all(
        iou(predicted_box, expected_box) >= threshold
        for predicted_box, expected_box in zip(predicted_boxes, expected_boxes)
    )
