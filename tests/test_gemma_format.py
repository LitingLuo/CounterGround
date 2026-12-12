import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.exp.run_benchmark import parse_response
from script.model.gemma import GemmaRunner


def test_gemma_runner_has_own_family():
    assert GemmaRunner.model_family == "gemma"


def test_gemma_response_wrappers():
    expected = [[100, 200, 300, 400]]
    samples = [
        "[[100, 200, 300, 400]]",
        "```json\n[[100, 200, 300, 400]]\n```",
        "<answer>[[100, 200, 300, 400]]</answer>",
        "Here is the answer: [[100, 200, 300, 400]]",
    ]
    for text in samples:
        assert parse_response(text, "gemma")["bboxes"] == expected
