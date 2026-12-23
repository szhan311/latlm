---
license: mit
library_name: transformers
language:
- en
tags:
- latlm
- custom_code
- text-generation
- parallel-decoding
---

# LatLM-482M

[Project page](https://szhan311.github.io/latlm-page/) · [GitHub code](https://github.com/szhan311/latlm) · [Interactive Space](https://huggingface.co/spaces/Shawn86/LatLM-Demo)

**Line-Parallel Language Models with Deferred Commitment**

LatLM predicts several lines of a document at once. Tokens occupy a grid.
A position becomes eligible after the tokens above it and to its left are
committed. One transformer scores all eligible positions. Changing the
decoding schedule changes how many predictions are accepted each round.

This is the **pretrained text model**. Use a short opening phrase, as you
would for document completion. Task-specific reasoning results require
separate fine-tuning. The model has no chat template or instruction tuning.

## Generate text

Tested with PyTorch 2.8 and Transformers 4.57.3 and 5.5.0. Install
`torch`, `transformers` and `safetensors`. Inspect the repository
code before enabling custom code. For reproducible use, pin both calls to
the same reviewed commit using `revision`.

```python
import torch
from transformers import AutoModel, AutoTokenizer

repo = "Shawn86/LatLM-482M"
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True).eval()
if torch.cuda.is_available():
    model = model.to("cuda")

print(model.generate_lines(tokenizer, "The history of astronomy", policy="fixed",
                           temperature=0.65, seed=42))
```

Use `generate_lines` for the two-dimensional lattice. The forward method
expects a compact lattice batch. Standard causal text-generation pipelines
expect a different input format.

| Schedule | Selection rule |
| --- | --- |
| `raster` | Commit the first legal position in row order. |
| `fixed` | Commit up to `width` legal positions in row order. |
| `defer` | Accept positions below or at the entropy threshold in nats. If none qualify, take the lowest-entropy candidates up to the width limit. |

```python
result = model.generate_lines(
    tokenizer, "The history of astronomy", policy="defer", threshold=2.0,
    width=6, temperature=0.7, seed=42, return_trace=True,
)
print(result["text"])
print(result["cells"], result["rounds"])
```

The threshold above is illustrative. The trace records candidate tokens,
entropy and commitment decisions for each round. Round counts exclude
the initial prompt, row anchors and padding. Measure latency separately.
Set `temperature=0` (the default) for greedy selection, which often repeats lines, or `max_rounds` for a partial grid.

## Checkpoint

- 24 layers, hidden size 1,280, 16 heads, feed-forward size 5,120.
- Two-axis rotary embeddings and tied input/output embeddings.
- Six rows, 66 columns including structural positions. The prompt occupies
  the start of the first row and can contain up to 64 tokens.
- Byte-level BPE with 8,192 entries, including four structural tokens.
- ClimbMix pretraining, approximately 13.1 billion sampled content-token
  exposures. Checkpoint step 589,687. Weights are stored in FP32 Safetensors.

## Limitations

The grid bounds the output length. A line can reach its limit mid-sentence.
Parallel lines can contradict one another, and confidence can be misplaced.
Generated text may contain inaccurate, biased or offensive material.
The included decoder prioritizes a readable implementation of the schedule.
It does not implement the CUDA graph optimizations used for timing experiments.

## Local interactive demo

Download [demo.py](https://huggingface.co/Shawn86/LatLM-482M/resolve/main/demo.py)
and run the following commands in its directory. The app loads the pinned
release on the first request. Use a GPU for faster generation.

```bash
python -m pip install torch transformers==4.57.3 safetensors gradio==6.11.0
python demo.py
```
