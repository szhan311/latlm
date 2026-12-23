"""Pretrain the lattice decoder on a tokenized corpus (latlm.corpus_build).

Each training example is one complete commit trajectory of a sampled
`rows`-high window, under a schedule drawn from the mixture; the compact
layout supervises every cell of it in one forward. Single GPU or torchrun.

  torchrun --nproc_per_node=2 -m latlm.stage1 --tokenized-corpus data/tokenized \\
      --rows 6 --max-line-tokens 64 --column-scale 66 --drop-void ...
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .data import LatLMBatch, TrainingExample, build_compact_batch
from .memmap_corpus import MemmapLatticeCorpus
from .model import LatLMConfig, FrontierCoupledTransformer, strip_legacy_state
from .objectives import LossWeights, latlm_loss
from .pretraining import STAGE1_SCHEDULES, StructuralTokens, build_validation_examples, sample_trajectory_example


@dataclass(frozen=True)
class Stage1ExperimentConfig:
    tokenized_corpus: str = ""  # required to train; other modules build this config just to load the tokenizer
    output_dir: str = "runs/stage1"
    seed: int = 0
    device: str = "auto"
    tokenizer_name: str = "tokenizers/base"
    local_files_only: bool = True
    rows: int = 6
    max_line_tokens: int = 64
    reflow: bool = False
    fixed_block: int | None = None
    # Divisor for the column feature: set it to max_line_tokens + 2. None
    # reproduces the pre-2026-08-26 leaky divisor (tests/test_leakage.py).
    column_scale: int | None = None
    # Leave void cells out of the compact sequence (data.build_compact_batch).
    drop_void: bool = False
    # Rolling rows: at most `active_rows` rows in progress
    # (row r starts once row r - active_rows has ended), attention limited to
    # `row_window` rows back, row feature per data.compact_features(row_scale=)
    # -- 0 for translation invariance. All None = the fixed-grid recipe.
    active_rows: int | None = None
    row_window: int | None = None
    row_scale: int | None = None
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.0
    train_steps: int = 500
    batch_size: int = 4
    num_workers: int = 0
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    # Step after which the LR decays linearly to zero at train_steps (None =
    # constant LR throughout, the historical behaviour). Not resume-immutable,
    # so a running constant-LR continuation can be given a final decay.
    lr_decay_from: int | None = None
    boundary_weight: float = 4.0
    schedules: tuple[str, ...] = STAGE1_SCHEDULES
    init_from: str | None = None   # weights only, fresh optimizer
    resume: str | None = None      # full state; data/optimizer config must match
    eval_examples: int = 256
    eval_batch_size: int = 8
    log_every: int = 25
    checkpoint_every: int = 100

    def __post_init__(self) -> None:
        positive = (self.rows, self.max_line_tokens, self.d_model, self.n_heads, self.n_layers,
                    self.d_ff, self.batch_size, self.eval_examples, self.eval_batch_size, self.log_every)
        if any(value <= 0 for value in positive):
            raise ValueError("lattice, model, batch, and evaluation sizes must be positive")
        if self.train_steps < 0 or self.checkpoint_every < 0 or self.num_workers < 0:
            raise ValueError("training steps, checkpoint interval, and worker count cannot be negative")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.boundary_weight <= 0:
            raise ValueError("optimizer values are invalid")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


def _distributed_context() -> tuple[int, int, int]:
    """Join a torchrun group if one exists; otherwise run as a single process."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")
    return rank, world_size, local_rank


def run_stage1_experiment(config: Stage1ExperimentConfig, *, tokenizer=None) -> dict[str, Any]:
    if not config.tokenized_corpus:
        raise ValueError("--tokenized-corpus is required")
    torch.manual_seed(config.seed)
    rank, world_size, local_rank = _distributed_context()
    device = torch.device(f"cuda:{local_rank}") if world_size > 1 else _resolve_device(config.device)
    if world_size > 1:
        torch.cuda.set_device(device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.set_float32_matmul_precision("high")

    tokenizer = tokenizer or _load_tokenizer(config)
    specials = StructuralTokens.from_tokenizer(tokenizer)
    void = specials.void if config.drop_void else None
    # The last 2% of documents are held out; the split is by document, not by
    # shard, so both sides see the same mixture.
    corpus_args = dict(rows=config.rows, specials=specials, reflow=config.reflow, fixed_block=config.fixed_block)
    train_corpus = MemmapLatticeCorpus(config.tokenized_corpus, document_range=(0.0, 0.98), **corpus_args)
    validation_corpus = MemmapLatticeCorpus(config.tokenized_corpus, document_range=(0.98, 1.0), **corpus_args)
    validation_examples = build_validation_examples(validation_corpus, config.eval_examples, seed=config.seed + 10_000,
                                                    max_active_rows=config.active_rows)
    print(json.dumps({"train_corpus": asdict(train_corpus.stats),
                      "validation_corpus": asdict(validation_corpus.stats)}), flush=True)

    model_config = LatLMConfig(
        vocab_size=len(tokenizer), d_model=config.d_model, n_heads=config.n_heads,
        n_layers=config.n_layers, d_ff=config.d_ff, dropout=config.dropout,
    )
    model = FrontierCoupledTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    trainable = model
    if world_size > 1:
        from torch.nn.parallel import DistributedDataParallel

        trainable = DistributedDataParallel(model, device_ids=[local_rank])
    history: list[dict[str, Any]] = []
    start_step = 0
    baseline: dict[str, Any] | None = None

    if config.init_from is not None:
        checkpoint = torch.load(config.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(strip_legacy_state(checkpoint["model"]))
        print(json.dumps({"initialised_from": config.init_from, "source_step": checkpoint.get("step")}), flush=True)

    if config.resume is not None:
        checkpoint = torch.load(config.resume, map_location="cpu", weights_only=False)
        _validate_checkpoint(checkpoint, config, model_config)
        model.load_state_dict(strip_legacy_state(checkpoint["model"]))
        optimizer.load_state_dict(_strip_legacy_optimizer_state(checkpoint, model))
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        history = list(checkpoint["history"])
        baseline = checkpoint["baseline"]
        start_step = int(checkpoint["step"])
        if start_step > config.train_steps:
            raise ValueError("checkpoint step exceeds requested train_steps")

    layout = dict(column_scale=config.column_scale, drop_void=void, row_window=config.row_window,
                  row_scale=config.row_scale)
    evaluate = functools.partial(
        evaluate_stage1, examples=validation_examples, tokenizer=tokenizer, device=device,
        batch_size=config.eval_batch_size, **layout)
    if baseline is None:
        baseline = evaluate(model)
        print(json.dumps({"validation_before": baseline}), flush=True)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pt"
    weights = LossWeights(boundary=config.boundary_weight)
    save = functools.partial(_save_checkpoint, checkpoint_path, model=model, optimizer=optimizer,
                             model_config=model_config, experiment_config=config, baseline=baseline)

    loader = torch.utils.data.DataLoader(
        _TrajectoryDataset(train_corpus, config.seed + 1, config.schedules, config.active_rows),
        batch_size=config.batch_size,
        sampler=range(start_step * config.batch_size * world_size + rank,
                      config.train_steps * config.batch_size * world_size, world_size),
        collate_fn=functools.partial(_collate, **layout),
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
    )
    # LATLM_STEP_PROFILE=1: per-step wall-time split (data wait / forward /
    # backward / optimizer) on rank 0, with a device sync at each cut.
    profile_mode = os.environ.get("LATLM_STEP_PROFILE", "")
    profile_steps = profile_mode == "all" or (profile_mode == "1" and rank == 0)
    mark = time.perf_counter()
    for step, (batch, schedule_counts) in enumerate(loader, start=start_step + 1):
        if profile_steps:
            t_data = time.perf_counter() - mark
        batch = batch.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = trainable(batch)
            loss = latlm_loss(logits, batch, weights, eol_token_id=specials.eol)
        if profile_steps:
            torch.cuda.synchronize(); t_fwd = time.perf_counter()
        loss.backward()
        if profile_steps:
            torch.cuda.synchronize(); t_bwd = time.perf_counter()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if config.lr_decay_from is not None and step > config.lr_decay_from:
            remaining = max(config.train_steps - step, 0) / max(config.train_steps - config.lr_decay_from, 1)
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * remaining
        optimizer.step()
        if profile_steps:
            torch.cuda.synchronize(); now = time.perf_counter()
            print(json.dumps({"profile_step": step, "rank": rank, "data_wait_ms": round(t_data * 1000),
                              "forward_ms": round((t_fwd - mark - t_data) * 1000),
                              "backward_ms": round((t_bwd - t_fwd) * 1000),
                              "optimizer_ms": round((now - t_bwd) * 1000)}), flush=True)
            mark = now

        if rank == 0 and (step == start_step + 1 or step % config.log_every == 0 or step == config.train_steps):
            record = {"step": step, "weighted_token_nll": float(loss.detach().cpu()),
                      "gradient_norm": float(gradient_norm.detach().cpu()),
                      "schedules": dict(sorted(schedule_counts.items())),
                      **_batch_slices(logits.detach(), batch)}
            history.append(record)
            print(json.dumps(record), flush=True)

        if rank == 0 and config.checkpoint_every and step % config.checkpoint_every == 0:
            save(step=step, history=history)

    final_metrics = evaluate(model)
    # Only rank 0 writes: three ranks writing one zip concurrently corrupted
    # the final checkpoint of a 263k-step run.
    if rank == 0:
        save(step=config.train_steps, history=history, validation=final_metrics)
    report: dict[str, Any] = {
        "config": asdict(config),
        "model_config": asdict(model_config),
        "device": str(device),
        "data": {"path": config.tokenized_corpus, "train_stats": asdict(train_corpus.stats),
                 "validation_stats": asdict(validation_corpus.stats), "structural_tokens": asdict(specials)},
        "training": {"resumed_from_step": start_step, "final_step": config.train_steps, "history": history},
        "validation": {"before": baseline, "after": final_metrics},
        "artifacts": {"checkpoint": str(checkpoint_path)},
    }
    report = _json_safe(report)
    if rank == 0:
        (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"validation_after": final_metrics, "report": str(output_dir / "report.json")}), flush=True)
    return report


class _TrajectoryDataset(torch.utils.data.Dataset):
    """Seed each example from its global index so workers stay reproducible:
    a step's batch depends only on the step number, which is what resume needs."""

    def __init__(self, corpus, seed: int, schedules: Sequence[str], active_rows: int | None = None) -> None:
        self.corpus, self.seed, self.schedules, self.active_rows = corpus, seed, tuple(schedules), active_rows

    def __getitem__(self, index: int) -> tuple[TrainingExample, str]:
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        return sample_trajectory_example(self.corpus, generator, schedules=self.schedules,
                                         max_active_rows=self.active_rows)


def _collate(items, **layout) -> tuple[LatLMBatch, Counter]:
    batch = build_compact_batch([example for example, _ in items], **layout)
    return batch, Counter(schedule for _, schedule in items)


@torch.no_grad()
def evaluate_stage1(model, *, examples, tokenizer, device, batch_size: int, **layout) -> dict[str, Any]:
    """Held-out NLL / bits-per-byte over content cells, split into line
    starts (column 1) and the rest of the line."""

    if not examples or batch_size <= 0:
        raise ValueError("evaluation needs examples and a positive batch size")
    device = torch.device(device)
    model.eval()
    totals = {name: {"nll": 0.0, "tokens": 0, "bytes": 0} for name in ("content", "line_start", "rest_of_line")}
    byte_cache: dict[int, int] = {}
    for start in range(0, len(examples), batch_size):
        batch = build_compact_batch(examples[start:start + batch_size], **layout).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(batch)
        token_losses = F.cross_entropy(logits.float().transpose(1, 2), batch.targets, ignore_index=-100, reduction="none")
        content = batch.is_query & batch.valid & batch.content_targets
        for name, mask in (("content", content), ("line_start", content & batch.coords[..., 1].eq(1)),
                           ("rest_of_line", content & batch.coords[..., 1].gt(1))):
            totals[name]["nll"] += float(token_losses[mask].sum().cpu())
            targets = batch.targets[mask].detach().cpu().tolist()
            totals[name]["tokens"] += len(targets)
            totals[name]["bytes"] += sum(_token_bytes(tokenizer, token, byte_cache) for token in targets)
    return {"examples": len(examples), **{name: _finalize_metrics(values) for name, values in totals.items()}}


def _batch_slices(logits: torch.Tensor, batch: LatLMBatch) -> dict[str, float | None]:
    losses = F.cross_entropy(logits.float().transpose(1, 2), batch.targets, ignore_index=-100, reduction="none")
    content = batch.is_query & batch.valid & batch.content_targets

    def mean(mask):
        return float(losses[mask].mean().cpu()) if mask.any() else None

    return {"content_nll": mean(content), "line_start_nll": mean(content & batch.coords[..., 1].eq(1)),
            "rest_of_line_nll": mean(content & batch.coords[..., 1].gt(1))}


def _token_bytes(tokenizer, token: int, cache: dict[int, int]) -> int:
    if token not in cache:
        text = tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        cache[token] = len(text.encode("utf-8"))
    return cache[token]


def _finalize_metrics(values: dict[str, float | int]) -> dict[str, float | int | None]:
    tokens, byte_count = int(values["tokens"]), int(values["bytes"])
    if not tokens:
        return {"nll": None, "perplexity": None, "bpb": None, "tokens": 0, "bytes": 0}
    nll = float(values["nll"]) / tokens
    return {"nll": nll, "perplexity": math.exp(min(nll, 80.0)),
            "bpb": float(values["nll"]) / (byte_count * math.log(2)) if byte_count else None,
            "tokens": tokens, "bytes": byte_count}


def _save_checkpoint(path: Path, *, step, model, optimizer, model_config, experiment_config,
                     history, baseline, validation=None) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "format_version": 1, "step": step,
        "model_config": asdict(model_config), "experiment_config": asdict(experiment_config),
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "history": history, "baseline": baseline, "validation": validation,
    }, tmp_path)
    tmp_path.replace(path)


def _validate_checkpoint(checkpoint, config: Stage1ExperimentConfig, model_config: LatLMConfig) -> None:
    if checkpoint.get("format_version") != 1:
        raise ValueError("unsupported Stage-1 checkpoint format")
    if LatLMConfig.from_dict(checkpoint["model_config"]) != model_config:
        raise ValueError("checkpoint model configuration does not match")
    stored = checkpoint.get("experiment_config", {})
    immutable = ("seed", "tokenizer_name", "rows", "max_line_tokens", "reflow", "fixed_block", "column_scale",
                 "drop_void", "active_rows", "row_window", "row_scale", "batch_size", "learning_rate",
                 "weight_decay", "boundary_weight", "eval_examples")
    current = asdict(config)
    changed = [key for key in immutable if stored.get(key) != current[key]]
    if changed:
        raise ValueError(f"checkpoint data/training configuration changed: {', '.join(changed)}")


def _strip_legacy_optimizer_state(checkpoint, model) -> dict:
    """Optimizer state of a checkpoint written with the legacy heads. Those
    heads were registered after every surviving module, so their parameters
    are the tail of the optimizer's parameter list: keep the leading ids."""

    state = checkpoint["optimizer"]
    keep = sum(1 for _ in model.parameters())
    legacy = sum(1 for k in checkpoint["model"] if k.startswith(("decision_head.", "coupling_projection.", "coupling_head.", "mtp_")))
    (group,) = state["param_groups"]
    if len(group["params"]) != keep + legacy:
        raise ValueError(f"optimizer has {len(group['params'])} parameters, expected {keep} + {legacy} legacy")
    return {"state": {i: v for i, v in state["state"].items() if i < keep},
            "param_groups": [{**group, "params": list(range(keep))}]}


def _load_tokenizer(config):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.tokenizer_name, local_files_only=config.local_files_only)


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return device


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _parse_args() -> Stage1ExperimentConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenized-corpus", required=True)
    parser.add_argument("--output-dir", default="runs/stage1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tokenizer-name", default="tokenizers/base")
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--max-line-tokens", type=int, default=64)
    parser.add_argument("--reflow", action="store_true")
    parser.add_argument("--fixed-block", type=int, default=None)
    parser.add_argument("--column-scale", type=int, default=None)
    parser.add_argument("--drop-void", action="store_true")
    parser.add_argument("--active-rows", type=int, default=None)
    parser.add_argument("--row-window", type=int, default=None)
    parser.add_argument("--row-scale", type=int, default=None, help="0 = no absolute row feature (rolling rows)")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--train-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--lr-decay-from", type=int, default=None)
    parser.add_argument("--boundary-weight", type=float, default=4.0)
    parser.add_argument("--schedules", nargs="+", default=list(STAGE1_SCHEDULES))
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--eval-examples", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    args = vars(parser.parse_args())
    args["schedules"] = tuple(args["schedules"])
    return Stage1ExperimentConfig(**args)


def main() -> None:
    run_stage1_experiment(_parse_args())


if __name__ == "__main__":
    main()
