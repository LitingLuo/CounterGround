<h1 align="center">
  <img src="docs/assets/counterground-emerald.svg" alt="CounterGround" width="452"/><br>
  When Conditions Change: Measuring Target-Set Robustness in Visual Grounding
</h1>

<div align="center">

[![License MIT](https://img.shields.io/badge/License-MIT-25944d.svg)](LICENSE)
[![arXiv 2612.19959](https://img.shields.io/badge/arXiv-2612.19959-b31b1b.svg)](https://arxiv.org/abs/2612.19959)
[![Website CounterGround](https://img.shields.io/badge/Website-CounterGround-0f766e.svg)](https://litingluo.github.io/CounterGround/)
<br>
[![Dataset 13,760 Cases](https://img.shields.io/badge/Dataset-13%2C760%20Cases-4420a8.svg)](https://huggingface.co/datasets/seebreezebubble/CounterGround)
[![Demo 5 Interactive Tasks](https://img.shields.io/badge/Demo-5%20Interactive%20Tasks-a15c11.svg)](https://litingluo.github.io/CounterGround/#tasks)
[![Model Qwen3-VL-8B LoRA](https://img.shields.io/badge/Model-Qwen3--VL--8B%20LoRA-0f766e.svg)](https://huggingface.co/seebreezebubble/CounterGround-Qwen3-VL-8B)

</div>

<p align="center">
  <a href="#-latest-news">News</a> |
  <a href="https://arxiv.org/abs/2612.19959">Paper</a> |
  <a href="https://litingluo.github.io/CounterGround/">Website</a> |
  <a href="https://huggingface.co/datasets/seebreezebubble/CounterGround">Dataset</a> |
  <a href="https://huggingface.co/seebreezebubble/CounterGround-Qwen3-VL-8B">Model</a> |
  <a href="https://litingluo.github.io/CounterGround/#tasks">Interactive Demo</a> |
  <a href="#-overview">Overview</a> |
  <a href="#-installation">Installation</a> |
  <a href="#-quick-start">Quick Start</a> |
  <a href="#-evaluation">Evaluation</a> |
  <a href="#-citation">Citation</a>
</p>

<h5 align="center">If you find CounterGround useful, please give us a star ⭐ on GitHub.</h5>

<p align="center"><em>When a condition changes, should the model point to the same object, a different one, or nothing at all?</em></p>

## 📣 Latest News

- 📄 **[Dec 2026]** We added the [arXiv paper](https://arxiv.org/abs/2612.19959) to the project page and repository.
- 🚀 **[Dec 2026]** We released the [benchmark code](script/), [compact demo](data_demo/), and [project website](https://litingluo.github.io/CounterGround/).

## 🎯 Interactive Demo

<p align="center">
  <a href="https://litingluo.github.io/CounterGround/#tasks"><img src="docs/assets/task-examples-hd.png" width="100%" alt="CounterGround examples showing how target boxes change across matched images and queries"/></a>
  <br>
  <strong><a href="https://litingluo.github.io/CounterGround/#tasks">Try all five tasks in your browser ↗</a></strong> · <a href="docs/assets/task-examples-hd.png?raw=true">View full resolution (4053 × 1675)</a>
</p>

Choose **Attribute**, **Quantity**, **Disambiguation**, **Spatial**, or **Language**. Compare the examples side by side and see which boxes change when one condition changes.

## 🔎 Overview

**CounterGround** tests whether vision-language models follow every condition in a grounding query. Each family groups examples that differ by a controlled change to the image or the wording. The correct answer may stay the same, move to another object, change in number or order, or become empty.

| Cases | Matched families | Unique images | Tasks | Test cases | Test families |
|:-----:|:----------------:|:-------------:|:-----:|:----------:|:-------------:|
| 13,760 | 3,844 | 3,714 | 5 | 1,024 | 303 |

### 📊 Dataset Statistics

<p align="center">
  <a href="docs/assets/dataset_composition.png?raw=true"><img src="docs/assets/dataset_composition.png" width="49%" alt="Five task shares, led by Disambiguation (49.7%) and Quantity (22.7%)"></a>
  <a href="docs/assets/object_category_distribution.png?raw=true"><img src="docs/assets/object_category_distribution.png" width="49%" alt="Target categories, led by furniture (14.2%), tableware and utensils (11.9%), and people (9.9%)"></a>
</p>

**Left · Dataset composition.** The inner ring shows the share of all 13,760 cases in each task. The outer ring shows the breakdown within each task.

**Right · Object categories.** Each target label counts once per image. Across 3,714 images, 72 have two labels, giving 3,786 unique image–label pairs.

### Dataset and model

The repository includes inference and evaluation code and a compact demo subset. Download the [full dataset](https://huggingface.co/datasets/seebreezebubble/CounterGround) and [Short-CoT LoRA adapter](https://huggingface.co/seebreezebubble/CounterGround-Qwen3-VL-8B) separately. The adapter requires the [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) base model.

## 📦 Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## ⚡ Quick Start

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

## 📊 Evaluation

The Test split contains 1,024 cases from 303 complete families. A non-empty case is correct only when the predicted boxes have the correct cardinality, order, and IoU@0.5 matches. An empty case requires the canonical empty prediction. Strict Family ACC counts a family as correct only when every matched member is correct.

## 📂 Repository Layout

```text
script/       inference, model runners, and evaluation code
data_demo/    compact public demo images and JSON examples
tests/        parser and smoke tests
docs/         GitHub Pages project website
```

## 📝 Citation

If you use CounterGround, please cite our [paper](https://arxiv.org/abs/2612.19959).

```bibtex
@misc{luo2026counterground,
  title={When Conditions Change: Measuring Target-Set Robustness in Visual Grounding},
  author={Liting Luo and Jing Yuan and Zemin Liu},
  year={2026},
  eprint={2612.19959},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2612.19959}
}
```

## 📜 License

The code in this repository is released under the [MIT License](LICENSE). The demo images, full dataset, base models, and external benchmark resources retain their original licenses and terms.
