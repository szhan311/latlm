# LatLM

[Project page](https://szhan311.github.io/latlm-page/) · [Hugging Face model](https://huggingface.co/Shawn86/LatLM-482M) · [Interactive Space](https://huggingface.co/spaces/Shawn86/LatLM-Demo)

**Line-Parallel Language Models with Deferred Commitment**

LatLM arranges text in rows. Each round scores the cells whose left and upper
neighbors are committed. The decoder can select one cell in row order, fill a
fixed width, or defer uncertain cells using a validation-calibrated entropy
threshold. All three schedules use the same weights.

## Setup

Run commands from the repository root with Python 3.10 or newer. Use relative
paths for inputs and outputs because experiment reports record CLI arguments.

```bash
python -m pip install -e '.[stage1,test]'
python -m pytest -q
```

The two local tokenizers have 8,192 and 8,268 tokens. The second extends the
first for reasoning tasks. Training data and checkpoints are separate.
CUDA kernels use Triton. The optional FlashAttention backend also needs
`flash_attn`. FlexAttention is off by default. Set
`LATLM_FLEX_ATTENTION=1` to enable it on supported GPUs.

## Text modeling

Place Parquet shards with a `text` column in `data/climbmix/`. The following
commands illustrate the workflow with the default training budgets. Set
architecture, batch size, learning rate and training steps explicitly for
large runs. The 482M architecture uses `--d-model 1280 --n-heads 16 --n-layers 24 --d-ff 5120`.

```bash
python -m latlm.corpus_build --split-sentences --wrap
python -m latlm.stage1 --tokenized-corpus data/tokenized --column-scale 66 --drop-void --output-dir runs/stage1
python -m latlm.ar_baseline --tokenized-corpus data/tokenized --content-only-loss --eol-loss --output-dir runs/ar_baseline
python -m latlm.ar_baseline --tokenized-corpus data/tokenized --layout lclm --output-dir runs/lclm
python -m latlm.gap --lattice runs/stage1 --ar runs/ar_baseline --lclm runs/lclm --output runs/gap.json
```

Use `latlm.boundary_nll` for loss by token position, `scripts/generation_quality.py`
for free generation and `scripts/bench_graph_decode.py` for decoding timings.

## Task training and evaluation

The example below fine-tunes on Records, freezes the threshold on validation
data and evaluates the three schedules on test data. Use a fresh output name
for each evaluation. For CPU evaluation, add `--device cpu` to both evaluation
commands.

```bash
python -m latlm.extend_vocab --checkpoint runs/stage1/checkpoint.pt --output runs/task_init.pt
python -m latlm.task_finetune --task records --init-from runs/task_init.pt --output-dir runs/records --row-window 32 --schedules row column diagonal random lclm
python -m latlm.reasoning_trace_eval --model latlm --task records --checkpoint runs/records/checkpoint.pt --split validation --examples 64 --calibrate --quantile 1 --output runs/calibration.json
python -m latlm.reasoning_trace_eval --model latlm --task records --checkpoint runs/records/checkpoint.pt --split test --policies raster fixed defer --threshold-file runs/calibration.json --output runs/test.json
```

| Experiment | Entry point or option |
|---|---|
| Independent lines | `--task records` or `--task list` |
| Branching traces | `--task dial --kind choice` with `--forks` |
| State tracking | `--task state` with `--depths` and a training row window covering the full prompt and solution |
| Modular and mixed chains | `--task arith`, optionally with `--arith-mode mixed --arith-dep 0.6 --arith-choice 0.3` |
| AR and LCLM baselines | `latlm.ar_finetune`, `latlm.lclm_finetune` |
| Reveal probe | `latlm.reveal_probe` |
| CUDA task latency | `latlm.task_latency --source runs/test.json` with its own backend-specific calibration |

The lattice and attention implementation lives in `latlm/lattice.py`,
`latlm/data.py` and `latlm/model.py`. See `latlm/task_decode.py` for reference
scheduling and `latlm/graph_decode.py` for incremental execution and cache reuse.

## Hugging Face release

[Model and usage examples](https://huggingface.co/Shawn86/LatLM-482M)

Install the stage1 dependencies and use Transformers 4.57.3 or 5.5.0,
the two versions tested with the adapter.
To run a local interface with custom prompts, install Gradio 6.11.0 and run
`python hf/demo.py`. It downloads a pinned revision of the model and its code.

To export a trusted base checkpoint to a fresh directory, run
`python -m scripts.export_hf runs/stage1/checkpoint.pt --output hf_model`.
The exporter checks parameter equality and frontier logits after reloading
with AutoModel. The included model card describes the released 482M weights.
