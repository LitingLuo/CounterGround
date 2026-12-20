# CounterGround: Visual Grounding under Controlled Change

[![Project Page](https://img.shields.io/badge/project-page-1d6b55)](https://litingluo.github.io/CounterGround/)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97-dataset-yellow)](https://huggingface.co/datasets/seebreezebubble/CounterGround)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97-model-yellow)](https://huggingface.co/seebreezebubble/CounterGround-Qwen3-VL-8B)
[![arXiv](https://img.shields.io/badge/arXiv-2612.19959-b31b1b)](https://arxiv.org/abs/2612.19959)

**[Project page](https://litingluo.github.io/CounterGround/) · [Dataset](https://huggingface.co/datasets/seebreezebubble/CounterGround) · [Short-CoT model](https://huggingface.co/seebreezebubble/CounterGround-Qwen3-VL-8B) · [Paper](https://arxiv.org/abs/2612.19959)**

CounterGround is a family-level visual grounding benchmark for measuring whether a model follows the complete visual and linguistic conditions that determine a referent. Instead of scoring image–query pairs in isolation, it constructs matched families whose target set may remain stable, rebind to another object, change cardinality or order, or become empty after a controlled intervention.

The repository contains public inference and evaluation code and a compact demo subset. It does **not** contain the full benchmark, model weights, training checkpoints, or private experiment results.

## Highlights

- 13,760 cases organized into 3,844 matched families and 3,714 unique images.
- Five tasks: Attribute, Quantity, Disambiguation, Spatial, and Language.
- Strict family-level evaluation in addition to case-level accuracy.
- A Short-CoT LoRA adaptation of Qwen3-VL-8B-Instruct for the main result.

## Tasks

CounterGround tests attribute following, quantity and ordering, multi-condition disambiguation, anchor-conditioned spatial reasoning, and language variation under fixed visual evidence. See the [project page](https://litingluo.github.io/CounterGround/) for interactive examples.

## Dataset and model

The full public dataset is available at [seebreezebubble/CounterGround](https://huggingface.co/datasets/seebreezebubble/CounterGround). The main Short-CoT adapter is available at [seebreezebubble/CounterGround-Qwen3-VL-8B](https://huggingface.co/seebreezebubble/CounterGround-Qwen3-VL-8B). The adapter requires the public `Qwen/Qwen3-VL-8B-Instruct` base model and does not redistribute it.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the compact demo

Validate the included data without loading a model:

```bash
python -m script.exp.run_benchmark \
  --task attribute \
  --data-json data_demo/test_set/attribute.json \
  --model demo \
  --model-path /path/to/model \
  --validate-data
```

For model inference, pass a local base-model directory with `--model-path`. For a PEFT adapter, pass `--adapter-path` as supported by the model runner. The demo is intentionally small and is not the complete benchmark.

## Evaluation protocol

The Test split contains 1,024 cases from 303 complete families. A non-empty case is correct only when the predicted boxes have the correct cardinality, order, and IoU@0.5 matches. An empty case requires the canonical empty prediction. Strict Family ACC counts a family as correct only when every matched member is correct.

## Repository layout

```text
script/       inference, model runners, and evaluation code
data_demo/    compact public demo images and JSON examples
tests/        parser and smoke tests
docs/         GitHub Pages project website
```

## Paper

The arXiv paper link will be added when the paper is publicly available.

## Citation

```bibtex
@inproceedings{counterground,
  title={When Conditions Change: Measuring Target-Set Robustness in Visual Grounding},
  author={Anonymous},
  year={2026}
}
```

## License

The code in this repository is released under Apache-2.0. The demo images, full dataset, base models, and external benchmark resources retain their original licenses and terms.
