"""Fine-tune the LCLM baseline on a reasoning task and decode it with its own
waterfall: the Line-Coupled Language Model column of the policy tables.

Layout (their SFT rule, `latlm.lclm_layout.compile_groups`): the prompt rows
are the sequential warmup lines, the solution rows are the waterfall, the
answer row is the tail decoded last. Loss on the solution rows only (their
SFT mask), <eol> at each row's end and <bos> at the tail's end included.
Recipe as `ar_finetune`: learning rate 1e-4, 3000 updates, batch 4, the
checkpoint with the best 16-problem validation probe.

Decoding ports `generate_multithread_v4` with the row count given, as the
lattice evaluation and the AR reference receive it: after the prompt is
prefilled, each forward feeds every active line's last sampled token and
starts one more line (the tail's anchor follows the last line's start by
one round, as in their layout), until all K solution lines have started; a line
retires when it samples <eol>; once every line has retired the tail is fed
<sot_tail> and decoded one token per forward until <bos>. Greedy. Rounds
are forwards after the prefill (their "per forward" accounting); the
reported reduction divides the sequential content-cell count by them.

  python -m latlm.lclm_finetune --task running --init-from runs/lclm/checkpoint.pt --output-dir runs/lclm_running
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from .ar_baseline import CausalLM, rope
from .ar_finetune import tasks
from .lclm_layout import compile_groups
from .pretraining import StructuralTokens
from .task_decode import render
from .stage1 import Stage1ExperimentConfig, _load_tokenizer

STRIDE = 256


def groups(packed, specials, context_rows):
    """(prompt lines, solution lines, answer line) as token lists."""
    structural = {specials.bos, specials.sot, specials.eol, specials.void}
    rows = [[int(t) for t in packed.targets[r] if int(t) not in structural] for r in range(packed.targets.shape[0])]
    prompt = [r for r in rows[:context_rows] if r]
    solution = rows[context_rows:]
    return prompt, solution[:-1], solution[-1]


def example_record(example, packed, specials, context_rows):
    """(example, tokens, targets, rope_idx, prompt lines, K, content cells):
    the training layout with prompt positions unsupervised."""
    prompt, middle, tail = groups(packed, specials, context_rows)
    lay = compile_groups(prompt, middle, tail, bos=specials.bos, sot=specials.sot, sot_tail=specials.void,
                         eot=specials.eol, stride=STRIDE)
    targets = [tg if th >= len(prompt) else -1 for tg, th in zip(lay.targets, lay.thread)]
    cells = sum(len(line) for line in middle) + len(tail)
    return example, lay.tokens, targets, lay.rope_idx, prompt, len(middle), cells


def load_examples(iterator, split, count, tokenizer, specials, args):
    out = []
    for example in iterator(split, count * 3 if count else None):
        packed = render(example, tokenizer, specials, cols=args.cols, context_rows=args.context_rows)
        if packed is not None:
            out.append(example_record(example, packed, specials, args.context_rows))
        if count and len(out) == count:
            break
    return out


class Cache:
    """Append-only K/V for one row, fed in row order with explicit rotary
    indices; each chunk is causal within itself (their row-order causal)."""

    def __init__(self, model, device):
        self.model, self.device = model, device
        self.k = [None] * len(model.blocks)
        self.v = [None] * len(model.blocks)

    @torch.no_grad()
    def forward(self, tokens: list[int], positions: list[int]) -> torch.Tensor:
        x = self.model.embed(torch.tensor([tokens], device=self.device))
        pos = torch.tensor([positions], device=self.device)
        n = len(tokens)
        for i, block in enumerate(self.model.blocks):
            batch, length, d = x.shape
            q, k, v = block.qkv(block.norm1(x)).chunk(3, dim=-1)
            shape = (batch, length, block.heads, d // block.heads)
            q = rope(q.view(shape).transpose(1, 2), positions=pos)
            k = rope(k.view(shape).transpose(1, 2), positions=pos)
            v = v.view(shape).transpose(1, 2)
            if self.k[i] is not None:
                k = torch.cat([self.k[i], k], dim=2); v = torch.cat([self.v[i], v], dim=2)
            self.k[i], self.v[i] = k, v
            mask = torch.ones(n, k.shape[2], dtype=torch.bool, device=self.device).tril(k.shape[2] - n)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + block.proj(a.transpose(1, 2).reshape(batch, length, d))
            x = x + block.down(F.gelu(block.up(block.norm2(x))))
        return self.model.head(self.model.norm(x))[0].float()


@torch.no_grad()
def generate(model, prompt_lines, k_lines, specials, device, max_len,
             temperature=0.0, top_p=0.95, generator=None, *, cache=None):
    """Their v4 waterfall with K solution lines given: (lines, tail, forwards).
    Greedy at temperature 0, else nucleus sampling with the shared rule."""
    from .graph_decode import _sample
    cache = Cache(model, device) if cache is None else cache
    toks, pos = [], []
    for t, line in enumerate(prompt_lines):  # prompt lines as sequential warmup threads
        toks += [specials.bos if t == 0 else specials.sot] + line
        pos += [t * STRIDE + s for s in range(len(line) + 1)]
    cache.forward(toks, pos)
    base = len(prompt_lines)
    tail_thread = base + k_lines
    lines = [[] for _ in range(k_lines)]
    queued, alive, step = {}, set(), [0] * k_lines
    started, tail_anchor_fed, forwards = 0, False, 0
    while started < k_lines or alive or not tail_anchor_fed:
        feed, fpos, owners = [], [], []
        for t in sorted(alive):
            feed.append(queued[t]); fpos.append((base + t) * STRIDE + step[t]); owners.append(t)
        if started < k_lines:
            t = started; started += 1
            feed.append(specials.sot); fpos.append((base + t) * STRIDE); owners.append(t)
        if forwards == k_lines and not tail_anchor_fed:  # zero-based waterfall round w == K
            feed.append(specials.sot); fpos.append(tail_thread * STRIDE); owners.append(None)
            tail_anchor_fed = True
        logits = cache.forward(feed, fpos); forwards += 1
        for t, s in zip(owners, _sample(logits, temperature, top_p, generator).tolist()):
            if t is None:
                continue
            step[t] += 1
            if s in (specials.eol, specials.bos, specials.void) or len(lines[t]) >= max_len:
                alive.discard(t); queued.pop(t, None)
            else:
                lines[t].append(s); queued[t] = s; alive.add(t)
    logits = cache.forward([specials.void], [tail_thread * STRIDE + 1]); forwards += 1  # <sot_tail>
    tail, s = [], 2
    while True:
        tok = int(_sample(logits, temperature, top_p, generator))
        if tok in (specials.bos, specials.eol, specials.void) or len(tail) >= max_len:
            break
        tail.append(tok)
        logits = cache.forward([tok], [tail_thread * STRIDE + s]); forwards += 1; s += 1
    return lines, tail, forwards


@torch.no_grad()
def accuracy(model, examples, tokenizer, specials, device, judge, args):
    model.eval()
    hits, outcomes, forwards, cells = 0, [], 0, 0
    for example, _tokens, _targets, _rope, prompt, k_lines, n_cells in examples:
        lines, tail, n = generate(model, prompt, k_lines, specials, device, args.cols)
        rows = [tokenizer.decode(line).strip() for line in lines] + [tokenizer.decode(tail).strip()]
        hit = judge(example, rows) if judge is not None else rows[-1] == example.answer.strip()
        hits += hit; outcomes.append(bool(hit)); forwards += n; cells += n_cells
    model.train()
    return hits / max(len(examples), 1), outcomes, forwards, cells


def batch_tensors(items, pad, device):
    length = max(len(item[1]) for item in items)
    inputs = torch.full((len(items), length), pad, dtype=torch.long)
    targets = torch.full((len(items), length), -100, dtype=torch.long)
    rope_idx = torch.zeros((len(items), length), dtype=torch.long)
    for i, (_, tokens, tg, rp, *_rest) in enumerate(items):
        inputs[i, :len(tokens)] = torch.tensor(tokens)
        targets[i, :len(tokens)] = torch.tensor([x if x >= 0 else -100 for x in tg])
        rope_idx[i, :len(tokens)] = torch.tensor(rp)
    return inputs.to(device), targets.to(device), rope_idx.to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=("running", "arith", "dial", "records", "list", "state", "carry"), default="running")
    from .state_transition import add_arguments
    add_arguments(p)
    from .digit_carry import add_arguments as add_carry_arguments
    add_carry_arguments(p)
    p.add_argument("--train-examples", type=int, default=None, help="limit generated training examples")
    p.add_argument("--density", type=float, default=0.5)
    p.add_argument("--kind", choices=("computable", "choice"), default="computable")
    p.add_argument("--forks", type=int, nargs="+", default=[1], help="dial choice: unreadable branch points per problem")
    p.add_argument("--init-from", default="runs/lclm/checkpoint.pt")
    p.add_argument("--tokenizer-name", default="tokenizers/tasks")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--context-rows", type=int, default=9)
    p.add_argument("--train-steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--examples", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depths", type=int, nargs="+", default=None, help="chain lengths for training and evaluation (default 3..8)")
    p.add_argument("--arith-mode", choices=("mixed",), default=None, help="arith: the mixed-structure problems")
    p.add_argument("--arith-dep", type=float, default=0.6, help="arith mixed: probability that a row needs the previous result")
    p.add_argument("--arith-choice", type=float, default=0.0, help="arith mixed: probability that an independent row is a free choice")
    p.add_argument("--value-limit", type=int, default=None, help="running totals: cap on the running value (default 30)")
    p.add_argument("--max-delta", type=int, default=None, help="running totals: largest step (default 6)")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = _load_tokenizer(Stage1ExperimentConfig(tokenizer_name=args.tokenizer_name, local_files_only=True))
    specials = StructuralTokens.from_tokenizer(tokenizer)
    ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
    old_vocab = ck["state_dict"]["embed.weight"].shape[0]
    model = CausalLM.from_checkpoint(ck, old_vocab, device)
    if len(tokenizer) > old_vocab:
        extra = torch.empty(len(tokenizer) - old_vocab, model.embed.weight.shape[1], device=device).normal_(std=0.02)
        model.embed = torch.nn.Embedding.from_pretrained(torch.cat([model.embed.weight.data, extra]), freeze=False)
        model.head.weight = model.embed.weight
    model.train()

    train_iter, evals = tasks(args)
    train = load_examples(train_iter, "train", args.train_examples, tokenizer, specials, args)
    probes = load_examples(train_iter, "validation", 16, tokenizer, specials, args)
    probe_judge = next(iter(evals.values()))[1]
    print(json.dumps({"train": len(train), "probes": len(probes), "vocab": len(tokenizer)}), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    gen = torch.Generator().manual_seed(args.seed)
    best, t0 = -1.0, time.time()
    for step in range(1, args.train_steps + 1):
        idx = torch.randint(len(train), (args.batch_size,), generator=gen).tolist()
        inputs, targets, rope_idx = batch_tensors([train[i] for i in idx], specials.void, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inputs, rope_idx)  # targets are per position in this layout: no shift
        loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), targets.view(-1), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.log_every == 0 or step == args.train_steps:
            acc, _, fw, cells = accuracy(model, probes, tokenizer, specials, device, probe_judge, args)
            print(json.dumps({"step": step, "train_nll": round(loss.item(), 4), "accuracy": acc,
                              "cells_per_forward": round(cells / max(fw, 1), 2),
                              "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
            state = {"state_dict": model.state_dict(), "config": {**ck["config"], "vocab_size": len(tokenizer)},
                     "step": step, "task": vars(args)}
            torch.save(state, os.path.join(args.output_dir, "checkpoint.pt"))
            if acc >= best:
                best = acc
                torch.save(state, os.path.join(args.output_dir, "best.pt"))

    best_ck = torch.load(os.path.join(args.output_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(best_ck["state_dict"])
    summary = {}
    for name, (iterator, judge) in evals.items():
        test = load_examples(iterator, "test", args.examples, tokenizer, specials, args)
        acc, outcomes, fw, cells = accuracy(model, test, tokenizer, specials, device, judge, args)
        summary[name] = {"accuracy": acc, "problems": len(test), "outcomes": outcomes,
                         "forwards": fw / len(test), "sequential_cells": cells / len(test),
                         "speedup": cells / max(fw, 1)}
        print(json.dumps({"test": name, **{k: v for k, v in summary[name].items() if k != "outcomes"}}), flush=True)
    json.dump({"init_from": args.init_from, "best_step": best_ck["step"], "best_probe": best, "args": vars(args),
               "summary": summary}, open(os.path.join(args.output_dir, "eval.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
