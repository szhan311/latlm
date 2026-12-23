"""The autoregressive twin: a causal transformer of matched width and depth
trained on the same tokenized corpus, flattened row-major with the same
structural tokens, so "does the lattice cost anything to model?" has a
number (latlm.gap compares the two on held-out documents).

  torchrun --nproc_per_node=2 -m latlm.ar_baseline --tokenized-corpus data/tokenized \\
      --d-model 1280 --n-layers 24 --content-only-loss --output-dir runs/ar_baseline
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .memmap_corpus import MemmapLatticeCorpus
from .pretraining import StructuralTokens


@dataclass(frozen=True)
class ARConfig:
    tokenized_corpus: str = ""
    output_dir: str = "runs/ar_baseline"
    tokenizer_name: str = "tokenizers/base"
    max_train_documents: int = 10**9  # documents to sample from; default: the whole training split
    rows: int = 6
    max_line_tokens: int = 64
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 1024
    context: int = 512
    train_steps: int = 20000
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    warmup_steps: int = 200
    # "cosine": warmup then cosine to zero at train_steps (the original twins).
    # "wsd": warmup, constant LR, then a linear decay to zero over the last
    # `decay_fraction` of train_steps -- extendable: a finished run can be
    # resumed with a larger train_steps and only the decay is redone.
    schedule: str = "cosine"
    decay_fraction: float = 0.15
    fixed_block: int | None = None  # constant row width, ignoring physical lines
    # Supervise content tokens only, as the lattice objective does by default.
    # False reproduces older twins, which also took loss on every EOL.
    content_only_loss: bool = False
    # With content_only_loss, also supervise <eol> (the lattice loss does since
    # 2026-08-30): a twin that never sees an EOL target cannot terminate a row
    # which spoils any generation-side comparison.
    eol_loss: bool = False
    eval_documents: int = 512
    log_every: int = 250
    checkpoint_every: int = 0  # 0 = only save at the end
    seed: int = 0
    device: str = "auto"
    local_files_only: bool = True
    # Weights-only continuation from a finished run's checkpoint.pt (its own
    # LR/warmup/train_steps apply fresh; no optimizer state carries over).
    init_from: str | None = None
    # Full-state resume (weights, optimizer, step, RNG) from a checkpoint.pt
    # written by this script; train_steps may be larger than the original.
    resume: str | None = None
    # "flat": the row-major twin. "lclm": the Line-Coupled Language Model's
    # layout (latlm.lclm_layout) -- lines interleaved as a staggered waterfall
    # with rotary index line * rope_stride + step; the same causal
    # transformer otherwise. content_only_loss / eol_loss do not apply: every
    # supervised position of the layout is trained, as in their code.
    layout: str = "flat"
    rope_stride: int = 256
    warmup_threshold: int = 16


def rope(x: torch.Tensor, base: float = 10000.0, offset: int = 0, positions: torch.Tensor | None = None) -> torch.Tensor:
    """Standard 1-D rotary embedding; `offset` is the absolute position of
    x's first entry, so a cached decode step rotates exactly as the full
    forward would. `positions` (batch x length) overrides the arithmetic
    positions with explicit rotary indices (the LCLM layout)."""

    *_, length, dim = x.shape
    half = dim // 2
    freqs = base ** (-torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    if positions is None:
        positions = torch.arange(offset, offset + length, device=x.device, dtype=torch.float32)
        angles = positions[:, None] * freqs
        cos, sin = angles.cos().to(x.dtype)[None, None], angles.sin().to(x.dtype)[None, None]
    else:
        angles = positions.float()[:, :, None] * freqs                       # (batch, length, half)
        cos, sin = angles.cos().to(x.dtype)[:, None], angles.sin().to(x.dtype)[:, None]
    left, right = x[..., :half], x[..., half:]
    return torch.cat([left * cos - right * sin, left * sin + right * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, d_model = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        shape = (batch, length, self.heads, d_model // self.heads)
        q = rope(q.view(shape).transpose(1, 2), positions=positions)
        k = rope(k.view(shape).transpose(1, 2), positions=positions)
        v = v.view(shape).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attended.transpose(1, 2).reshape(batch, length, d_model))
        return x + self.down(F.gelu(self.up(self.norm2(x))))

    def forward_cached(self, x: torch.Tensor, cache: dict, offset: int) -> torch.Tensor:
        """Causal forward for new positions [offset, offset+len) against an
        append-only K/V cache ("k", "v": batch x heads x past x dim), updated
        in place."""

        batch, length, d_model = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        shape = (batch, length, self.heads, d_model // self.heads)
        q = rope(q.view(shape).transpose(1, 2), offset=offset)
        k = rope(k.view(shape).transpose(1, 2), offset=offset)
        v = v.view(shape).transpose(1, 2)
        if "k" in cache:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
        if length == 1:
            attended = F.scaled_dot_product_attention(q, k, v)
        else:
            past = k.shape[2] - length
            mask = torch.ones(length, k.shape[2], dtype=torch.bool, device=x.device).tril(past)
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(attended.transpose(1, 2).reshape(batch, length, d_model))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class CausalLM(nn.Module):
    def __init__(self, vocab_size: int, config: ARConfig) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config.d_model, config.n_heads, config.d_ff) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, vocab_size, bias=False)
        self.apply(self._init)
        # Tied after init so the shared matrix keeps the embedding's scale.
        self.head.weight = self.embed.weight

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, positions)
        return self.head(self.norm(x))

    def empty_cache(self) -> list[dict]:
        return [{} for _ in self.blocks]

    def step(self, tokens: torch.Tensor, cache: list[dict], offset: int) -> torch.Tensor:
        """Logits for `tokens` (batch x new) appended at absolute position
        `offset`; the whole prompt at offset 0 is the prefill."""

        x = self.embed(tokens)
        for block, layer_cache in zip(self.blocks, cache):
            x = block.forward_cached(x, layer_cache, offset)
        return self.head(self.norm(x))

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, vocab_size: int, device="cpu") -> CausalLM:
        fields = {k: v for k, v in checkpoint["config"].items() if k in ARConfig.__dataclass_fields__}
        model = cls(vocab_size, ARConfig(**fields)).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval()


def stream_from_memmap(corpus, context: int, documents: int):
    """Every context-sized window of the first `documents` documents, as
    (tokens, content flags): the held-out evaluation set."""

    sequences = []
    for index in range(min(documents, len(corpus))):
        tokens, content = _document_stream(corpus, corpus.first_document + index)
        for start in range(0, max(len(tokens) - 1, 1), context):
            window = tokens[start:start + context + 1]
            if len(window) >= 2:
                sequences.append((window, content[start:start + context + 1]))
    return sequences


def _document_stream(corpus, doc: int) -> tuple[list[int], list[bool]]:
    line_count = int(corpus.doc_lines[doc])
    base = int(corpus.doc_offsets[doc])
    fixed_block = getattr(corpus, "fixed_block", None)
    tokens = [corpus.specials.bos, corpus.specials.sot]
    content = [False, False]
    if fixed_block is not None:
        stream = [int(token) for row in range(line_count) for token in corpus._line(base + row)]
        rows = [stream[start:start + fixed_block] for start in range(0, len(stream), fixed_block)]
    else:
        rows = [[int(token) for token in corpus._line(base + row)] for row in range(line_count)]
    for row in rows:
        tokens.extend(row)
        content.extend([True] * len(row))
        tokens.append(corpus.specials.eol)
        content.append(False)
    return tokens, content


def sample_window(corpus, context: int, documents: int, generator) -> tuple[list[int], list[bool]]:
    """One training window: a document drawn uniformly from the first
    `documents` of the corpus (the lattice samples documents the same way),
    then one of its context-sized chunks uniformly. Nothing is materialised,
    so the twin trains on the whole corpus instead of a subset held in RAM."""

    doc = corpus.first_document + int(torch.randint(min(documents, len(corpus)), (), generator=generator))
    tokens, content = _document_stream(corpus, doc)
    chunks = max((len(tokens) - 2) // context + 1, 1)
    start = context * int(torch.randint(chunks, (), generator=generator))
    return tokens[start:start + context + 1], content[start:start + context + 1]


def _document_lines(corpus, doc: int) -> list[list[int]]:
    base = int(corpus.doc_offsets[doc])
    return [[int(token) for token in corpus._line(base + row)] for row in range(int(corpus.doc_lines[doc]))]


def lclm_window(corpus, config, specials, generator, documents: int, budget: int):
    """One LCLM document for training: a document drawn uniformly, a start
    line drawn uniformly, and as many consecutive lines as compile within
    `budget` positions (the compiled length of n >= 2 lines is their tokens
    plus n + 1 specials; of one line, its tokens plus one). Their loader
    packs whole documents and skips those longer than the context; ours are
    windows of whole lines so that long documents are not dropped, as the
    twin's chunks and the lattice's six-row windows do not drop them."""
    from .lclm_layout import compile_doc
    doc = corpus.first_document + int(torch.randint(min(documents, len(corpus)), (), generator=generator))
    n_lines, base = int(corpus.doc_lines[doc]), int(corpus.doc_offsets[doc])
    start = int(torch.randint(n_lines, (), generator=generator))
    taken, total = [], 0
    for row in range(start, n_lines):  # read lines lazily: documents can be thousands of lines
        line = [int(token) for token in corpus._line(base + row)]
        if not line:
            continue
        n = len(taken) + 1
        if total + len(line) + (n + 1 if n >= 2 else 1) > budget:
            break
        taken.append(line); total += len(line)
    if not taken:
        return None
    return compile_doc(taken, bos=specials.bos, sot=specials.sot, sot_tail=specials.void, eot=specials.eol,
                       stride=config.rope_stride, warmup_threshold=config.warmup_threshold)


def lclm_row(corpus, config, specials, generator, documents: int):
    """One packed training row: windows added first-fit until fewer than
    eight positions remain or eight windows are packed."""
    from .lclm_layout import pack_rows
    docs, used = [], 0
    while used < config.context - 8 and len(docs) < 8:
        window = lclm_window(corpus, config, specials, generator, documents, config.context - used)
        if window is None:
            break
        docs.append(window); used += len(window.tokens)
    return pack_rows(docs, config.context, config.rope_stride, pad=specials.void)


def lclm_eval_rows(corpus, config, specials, documents: int):
    """Held-out documents under the layout, each split into windows of whole
    lines that fit the context, one document per row (no packing)."""
    from .lclm_layout import compile_doc, pack_rows
    rows = []
    for index in range(min(documents, len(corpus))):
        lines = [line for line in _document_lines(corpus, corpus.first_document + index) if line]
        while lines:
            taken, total = [], 0
            for line in lines:
                n = len(taken) + 1
                if total + len(line) + (n + 1 if n >= 2 else 1) > config.context:
                    break
                taken.append(line); total += len(line)
            if not taken:
                lines = lines[1:]  # a single line longer than the context: skip it
                continue
            lay = compile_doc(taken, bos=specials.bos, sot=specials.sot, sot_tail=specials.void, eot=specials.eol,
                              stride=config.rope_stride, warmup_threshold=config.warmup_threshold)
            rows.append(pack_rows([lay], config.context, config.rope_stride, pad=specials.void)[:3])
            lines = lines[len(taken):]
    return rows


@torch.inference_mode()
def evaluate_lclm(model, rows, tokenizer, specials, device, batch_size: int = 16) -> dict:
    """Held-out NLL and bits per byte over content targets of the LCLM
    layout (special-token targets excluded, as in their reported loss)."""
    model.eval()
    special = torch.tensor(sorted({specials.bos, specials.sot, specials.eol, specials.void}))
    cache: dict[int, int] = {}
    total_nll = total_tokens = total_bytes = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        tokens = torch.tensor([r[0] for r in chunk], device=device)
        targets = torch.tensor([r[1] for r in chunk], device=device)
        rope_idx = torch.tensor([r[2] for r in chunk], device=device)
        logits = model(tokens, rope_idx)
        losses = F.cross_entropy(logits.float().transpose(1, 2), targets.clamp_min(0), reduction="none")
        keep = (targets >= 0) & ~torch.isin(targets, special.to(device))
        total_nll += float((losses * keep).sum())
        kept = targets[keep].cpu().tolist()
        total_tokens += len(kept)
        total_bytes += sum(token_bytes(tokenizer, t, cache) for t in kept)
    model.train()
    return {"content_nll": total_nll / max(total_tokens, 1),
            "content_bpb": total_nll / (total_bytes * math.log(2)) if total_bytes else None,
            "tokens": total_tokens, "bytes": total_bytes}


def token_bytes(tokenizer, token: int, cache: dict[int, int]) -> int:
    if token not in cache:
        cache[token] = len(tokenizer.decode([token]).encode("utf-8"))
    return cache[token]


@torch.inference_mode()
def evaluate(model, sequences, tokenizer, device, batch_size: int = 16) -> dict:
    """Held-out NLL and bits per byte over content tokens."""

    model.eval()
    cache: dict[int, int] = {}
    total_nll = total_tokens = total_bytes = 0
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start:start + batch_size]
        width = max(len(tokens) for tokens, _ in chunk)
        padded = torch.zeros((len(chunk), width), dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.bool)
        for row, (tokens, flags) in enumerate(chunk):
            padded[row, :len(tokens)] = torch.tensor(tokens)
            mask[row, :len(flags)] = torch.tensor(flags)
        padded = padded.to(device)
        logits = model(padded[:, :-1])
        losses = F.cross_entropy(logits.float().transpose(1, 2), padded[:, 1:], reduction="none")
        target_mask = mask[:, 1:].to(device)
        total_nll += float((losses * target_mask).sum())
        targets = padded[:, 1:][target_mask].cpu().tolist()
        total_tokens += len(targets)
        total_bytes += sum(token_bytes(tokenizer, t, cache) for t in targets)
    model.train()
    return {"content_nll": total_nll / max(total_tokens, 1),
            "content_bpb": total_nll / (total_bytes * math.log(2)) if total_bytes else None,
            "tokens": total_tokens, "bytes": total_bytes}


def lr_factor(config: ARConfig, step: int) -> float:
    warm = min(1.0, (step + 1) / config.warmup_steps)
    if config.schedule == "cosine":
        return warm * 0.5 * (1 + math.cos(math.pi * step / config.train_steps))
    if config.schedule == "wsd":
        decay_start = int(config.train_steps * (1 - config.decay_fraction))
        if step < decay_start:
            return warm
        return max(0.0, (config.train_steps - step) / max(config.train_steps - decay_start, 1))
    raise ValueError(f"unknown schedule {config.schedule}")


def run(config: ARConfig) -> dict[str, Any] | None:
    from .stage1 import _load_tokenizer, _resolve_device

    torch.manual_seed(config.seed)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if world_size > 1:
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = _resolve_device(config.device)
    tokenizer = _load_tokenizer(config)
    specials = StructuralTokens.from_tokenizer(tokenizer)
    corpus_args = dict(rows=config.rows, specials=specials, fixed_block=config.fixed_block)
    corpus = MemmapLatticeCorpus(config.tokenized_corpus, document_range=(0.0, 0.98), **corpus_args)
    held_out = MemmapLatticeCorpus(config.tokenized_corpus, document_range=(0.98, 1.0), **corpus_args)
    if config.layout == "lclm":
        eval_rows = lclm_eval_rows(held_out, config, specials, config.eval_documents)
        evaluate_fn = lambda m: evaluate_lclm(m, eval_rows, tokenizer, specials, device)  # noqa: E731
    else:
        eval_sequences = stream_from_memmap(held_out, config.context, config.eval_documents)
        evaluate_fn = lambda m: evaluate(m, eval_sequences, tokenizer, device)  # noqa: E731

    eol_id = int(specials.eol)
    model = CausalLM(len(tokenizer), config).to(device)
    if config.init_from:
        source = torch.load(config.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(source["state_dict"])
        print(json.dumps({"initialised_from": config.init_from}), flush=True)
    parameters = sum(p.numel() for p in model.parameters())
    print(json.dumps({"parameters": parameters, "train_documents": min(config.max_train_documents, len(corpus))}), flush=True)

    trainable = model
    if world_size > 1:
        from torch.nn.parallel import DistributedDataParallel

        trainable = DistributedDataParallel(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(config, step))
    generator = torch.Generator().manual_seed(config.seed + 1000 * rank)
    start_step = 0
    if config.resume:
        source = torch.load(config.resume, map_location="cpu", weights_only=False)
        if "optimizer" not in source:
            raise ValueError("this checkpoint has weights only; use --init-from")
        model.load_state_dict(source["state_dict"])
        optimizer.load_state_dict(source["optimizer"])
        start_step = int(source["step"])
        for _ in range(start_step):
            schedule.step()
        generator.set_state(source["generator"])
        history = list(source["history"])
        print(json.dumps({"resumed_from": config.resume, "step": start_step}), flush=True)
    else:
        history = [{"step": 0, **evaluate_fn(model)}]
        print(json.dumps(history[-1]), flush=True)

    def save(step):
        directory = Path(config.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / "checkpoint.pt.tmp"
        torch.save({"state_dict": model.state_dict(), "config": asdict(config), "step": step,
                    "optimizer": optimizer.state_dict(), "generator": generator.get_state(),
                    "history": history}, tmp)
        tmp.replace(directory / "checkpoint.pt")

    last_log = time.perf_counter()
    for step in range(start_step + 1, config.train_steps + 1):
        if config.layout == "lclm":
            rows = [lclm_row(corpus, config, specials, generator, config.max_train_documents)
                    for _ in range(config.batch_size)]
            tokens = torch.tensor([r[0] for r in rows], device=device)
            targets = torch.tensor([r[1] for r in rows], device=device)
            rope_idx = torch.tensor([r[2] for r in rows], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = trainable(tokens, rope_idx)
            losses = F.cross_entropy(logits.float().transpose(1, 2), targets.clamp_min(0), reduction="none")
            target_mask = targets >= 0
            loss = (losses * target_mask).sum() / target_mask.sum().clamp_min(1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if rank == 0 and config.checkpoint_every and step % config.checkpoint_every == 0:
                save(step)
            if rank == 0 and step % config.log_every == 0:
                now = time.perf_counter()
                print(json.dumps({"step": step, "train_nll": loss.item(), "supervised_per_row": float(target_mask.sum()) / len(rows),
                                  "documents_per_row": sum(r[3] for r in rows) / len(rows),
                                  "seconds_per_step": round((now - last_log) / config.log_every, 3)}), flush=True)
                last_log = now
            if rank == 0 and (step % (config.log_every * 8) == 0 or step == config.train_steps):
                history.append({"step": step, **evaluate_fn(model)})
                print(json.dumps(history[-1]), flush=True)
            continue
        chunk = [sample_window(corpus, config.context, config.max_train_documents, generator)
                 for _ in range(config.batch_size)]
        width = max(len(tokens) for tokens, _ in chunk)
        padded = torch.zeros((len(chunk), width), dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.bool)
        content = torch.zeros((len(chunk), width), dtype=torch.bool)
        for row, (tokens, flags) in enumerate(chunk):
            padded[row, :len(tokens)] = torch.tensor(tokens)
            mask[row, :len(tokens)] = True
            content[row, :len(flags)] = torch.tensor(flags)
        padded, mask, content = padded.to(device), mask.to(device), content.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = trainable(padded[:, :-1])
        losses = F.cross_entropy(logits.float().transpose(1, 2), padded[:, 1:], reduction="none")
        target_mask = mask[:, 1:]
        if config.content_only_loss:
            keep = content[:, 1:]
            if config.eol_loss:
                keep = keep | (padded[:, 1:] == eol_id)
            target_mask = target_mask & keep
        loss = (losses * target_mask).sum() / target_mask.sum().clamp_min(1)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if rank == 0 and config.checkpoint_every and step % config.checkpoint_every == 0:
            save(step)
        if rank == 0 and step % config.log_every == 0:
            print(json.dumps({"step": step, "train_nll": float(loss.detach())}), flush=True)
        if rank == 0 and (step % (config.log_every * 8) == 0 or step == config.train_steps):
            history.append({"step": step, **evaluate_fn(model)})
            print(json.dumps(history[-1]), flush=True)

    if rank != 0:
        # Only rank 0 writes: concurrent writes of one checkpoint corrupted a run.
        return None
    report = {"config": asdict(config), "parameters": parameters,
              "data": {"path": config.tokenized_corpus, "tokens": corpus.stats.content_tokens},
              "history": history, "final": history[-1]}
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    save(config.train_steps)
    print(json.dumps({"report": str(output / "report.json"), "final": history[-1]}), flush=True)
    return report


def _parse_args() -> ARConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for field, value in asdict(ARConfig()).items():
        flag = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(flag, action="store_true")
        elif value is None:
            parser.add_argument(flag, default=None)
        else:
            parser.add_argument(flag, type=type(value), default=value)
    parser.add_argument("--offline", action="store_true", help="alias of --local-files-only")
    args = vars(parser.parse_args())
    args["local_files_only"] = args.pop("offline") or args["local_files_only"]
    if not args["tokenized_corpus"]:
        parser.error("--tokenized-corpus is required")
    return ARConfig(**args)


def main() -> None:
    run(_parse_args())


if __name__ == "__main__":
    main()
