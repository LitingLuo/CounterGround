# CounterGround: Visual Grounding Benchmark

This repository contains the public inference and evaluation code for
CounterGround, together with a compact demo subset. It does not contain the
full benchmark, model weights, training checkpoints, or private experiment
results.

## Resources

- Dataset: [seebreezebubble/CounterGround](https://huggingface.co/datasets/seebreezebubble/CounterGround)
- Main Short-CoT LoRA adapter: [seebreezebubble/CounterGround-Qwen3-VL-8B](https://huggingface.co/seebreezebubble/CounterGround-Qwen3-VL-8B)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The demo data are intentionally small. Full benchmark data and model weights
are distributed through the Hugging Face repositories above. Base models remain
subject to their original licenses and terms.

## Run the demo

Validate the included data without loading a model:

```bash
python -m script.exp.run_benchmark \
  --task attribute \
  --data-json data_demo/test_set/attribute.json \
  --model demo \
  --model-path /path/to/model \
  --validate-data
```

For model inference, pass a local base-model directory with `--model-path`.
For a PEFT adapter, also pass `--adapter-path` as supported by the model
runner. The Qwen3-VL model family is handled by `script/model/qwen3_vl.py`.

## Gemma output format

Gemma is prompted to return only a JSON array of normalized boxes:

```json
[[x1, y1, x2, y2]]
```

The parser also accepts a fenced JSON block, an `<answer>...</answer>` block,
or a short textual prefix/suffix, and normalizes all of them to the same
bounding-box representation. Coordinates are normalized to 0--1000.

## Citation and external resources

Please cite the CounterGround paper and the Qwen/Gemma model papers when using
this code. Demo images and any external benchmark resources retain the terms of
their original sources; consult the accompanying paper and source repositories
before redistribution.

## License

The code in this repository is released under Apache-2.0. External models and
demo data may have separate licenses and are not relicensed by this repository.
