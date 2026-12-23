"""Fine-tune the autoregressive twin on a reasoning task and decode it
greedily: the independent sequential baseline for the lattice's policy
tables (the lattice's own raster decode is a policy control, not an AR
model).

Same recipe as `task_finetune`: the task's own generators, learning rate
1e-4, 3000 updates, checkpoint chosen by a 16-problem validation probe. The
example is rendered exactly as for the lattice (`task_decode.render`) and
flattened the way the twin was pretrained (`gap.ar_sequence`): <bos> <sot>
question <eol> then one solution row per <eol>. Loss on the solution rows,
their <eol> included. Decoding stops after the reference number of rows,
which is the structure the lattice evaluation also receives; rows are then
judged with the task's judge (or the answer row's exact match).

  python -m latlm.ar_finetune --task running --output-dir runs/ar_running
  python -m latlm.ar_finetune --task dial --density 0.5 --kind computable --output-dir runs/ar_dial_d05
  python -m latlm.ar_finetune --task arith --output-dir runs/ar_arith
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from .ar_baseline import CausalLM
from .pretraining import StructuralTokens
from .task_decode import render  # the shared task layout
from .stage1 import Stage1ExperimentConfig, _load_tokenizer


def flatten(packed, specials, context_rows):
    """(tokens, supervised flags): the twin's pretraining layout, empty
    context rows dropped; the prompt part is everything before the first
    solution row."""
    tokens, flags = [specials.bos, specials.sot], [False, False]
    structural = {specials.bos, specials.sot, specials.eol, specials.void}
    prompt_len = None
    for r in range(packed.targets.shape[0]):
        row = [int(t) for t in packed.targets[r] if int(t) not in structural]
        if r < context_rows:
            if row:
                tokens += row + [specials.eol]; flags += [False] * (len(row) + 1)
            continue
        if prompt_len is None:
            prompt_len = len(tokens)
        tokens += row + [specials.eol]; flags += [True] * (len(row) + 1)
    return tokens, flags, prompt_len


def tasks(args):
    """(train iterator, {eval name: (iterator, judge)}); `args.depths` (chain
    lengths, default the generators' 3..8) applies to training and evaluation."""
    kw = {"depths": tuple(args.depths)} if getattr(args, "depths", None) else {}
    if args.task == "state":
        from .state_transition import task_iterator, judge
        it = task_iterator(args)
        return it, {"state": (it, judge)}
    if args.task == "carry":
        from .digit_carry import task_iterator, judge
        it = task_iterator(args)
        return it, {"carry": (it, judge)}
    if args.task == "running":
        from .running_state import iter_running
        rkw = dict(kw)
        if getattr(args, "value_limit", None): rkw["value_limit"] = args.value_limit
        if getattr(args, "max_delta", None): rkw["max_delta"] = args.max_delta
        return (lambda split, n=None: iter_running(split, n, **rkw),
                {"running_dep": (lambda split, n=None: iter_running(split, n, dependent=True, **rkw), None),
                 "running_ind": (lambda split, n=None: iter_running(split, n, dependent=False, **rkw), None)})
    if args.task == "arith":
        from .arith_chain import iter_arith
        if getattr(args, "arith_mode", None) == "mixed":
            mkw = dict(kw, mode="mixed", dep=getattr(args, "arith_dep", 0.6), choice=getattr(args, "arith_choice", 0.0))
            judge = None
            if mkw["choice"] > 0:
                from .trace_scoring import score_rows  # free choices: the reference answer is one of several
                judge = lambda ex, rows: score_rows(ex, rows, "arith")["full_trace_correct"]  # noqa: E731
            return (lambda split, n=None: iter_arith(split, n, **mkw),
                    {"arith_mixed": (lambda split, n=None: iter_arith(split, n, **mkw), judge)})
        return (lambda split, n=None: iter_arith(split, n, **kw),
                {"arith_dep": (lambda split, n=None: iter_arith(split, n, dependent=True, **kw), None),
                 "arith_ind": (lambda split, n=None: iter_arith(split, n, dependent=False, **kw), None)})
    if args.task == "dial":
        from .dial import iter_dial, judge
        it = lambda split, n=None: iter_dial(split, n, density=args.density, kind=args.kind,  # noqa: E731
                                             forks=tuple(args.forks), **kw)
        tag = f"dial_{args.kind}_d{args.density:g}" + ("" if args.forks == [1] else "_f" + "".join(map(str, args.forks)))
        return it, {tag: (it, judge)}
    if args.task == "records":
        from .records import iter_records, judge
        return iter_records, {"records": (iter_records, judge)}
    if args.task == "list":
        from .list_batch import iter_list, judge
        return iter_list, {"list": (iter_list, judge)}
    raise ValueError(args.task)


def load_examples(iterator, split, count, tokenizer, specials, args):
    out = []
    for example in iterator(split, count * 3 if count else None):
        packed = render(example, tokenizer, specials, cols=args.cols, context_rows=args.context_rows)
        if packed is not None:
            out.append((example, *flatten(packed, specials, args.context_rows)))
        if count and len(out) == count:
            break
    return out


@torch.no_grad()
def generate(model, prompt, rows, specials, device, max_tokens,
             temperature=0.0, top_p=0.95, generator=None):
    """Continuation of `prompt`, stopped after `rows` <eol>s. Greedy at
    temperature 0, else nucleus sampling with the shared rule."""
    from .graph_decode import _sample
    cache = model.empty_cache()
    logits = model.step(torch.tensor([prompt], device=device), cache, offset=0)[0, -1]
    out, offset, ended = [], len(prompt), 0
    for _ in range(max_tokens):
        tok = int(_sample(logits, temperature, top_p, generator))
        out.append(tok)
        if tok == specials.eol:
            ended += 1
            if ended == rows:
                break
        logits = model.step(torch.tensor([[tok]], device=device), cache, offset=offset)[0, -1]
        offset += 1
    return out


def decode_rows(tokens, tokenizer, specials):
    rows, cur = [], []
    for t in tokens:
        if t == specials.eol:
            rows.append(tokenizer.decode(cur).strip()); cur = []
        else:
            cur.append(t)
    if cur:
        rows.append(tokenizer.decode(cur).strip())
    return rows


@torch.no_grad()
def accuracy(model, examples, tokenizer, specials, device, judge, args):
    model.eval()
    hits, outcomes = 0, []
    for example, tokens, flags, prompt_len in examples:
        n_rows = len(example.steps) + 1
        gen = generate(model, tokens[:prompt_len], n_rows, specials, device, max_tokens=n_rows * args.cols)
        rows = decode_rows(gen, tokenizer, specials)
        hit = judge(example, rows) if judge is not None else bool(rows) and rows[-1] == example.answer.strip()
        hits += hit; outcomes.append(bool(hit))
    model.train()
    return hits / max(len(examples), 1), outcomes


def batch_tensors(items, pad, device):
    length = max(len(t) for _, t, _, _ in items)
    inputs = torch.full((len(items), length), pad, dtype=torch.long)
    targets = torch.full((len(items), length), -100, dtype=torch.long)
    for i, (_, tokens, flags, _) in enumerate(items):
        inputs[i, :len(tokens)] = torch.tensor(tokens)
        sup = [t if f else -100 for t, f in zip(tokens, flags)]
        targets[i, :len(tokens)] = torch.tensor(sup)
    return inputs[:, :-1].to(device), targets[:, 1:].to(device)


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
    p.add_argument("--forks", type=int, nargs="+", default=[1], help="dial choice: unreadable branch points per problem (cycled as a mixture)")
    p.add_argument("--init-from", default="runs/ar_baseline/checkpoint.pt")
    p.add_argument("--tokenizer-name", default="tokenizers/tasks")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--context-rows", type=int, default=9)
    p.add_argument("--train-steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--examples", type=int, default=200, help="test problems per evaluation")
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
    if len(tokenizer) > old_vocab:  # the task tokenizer appends entity tokens; grow the tied matrix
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
        inputs, targets = batch_tensors([train[i] for i in idx], specials.void, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inputs)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.log_every == 0 or step == args.train_steps:
            acc, _ = accuracy(model, probes, tokenizer, specials, device, probe_judge, args)
            record = {"step": step, "train_nll": round(loss.item(), 4), "accuracy": acc,
                      "minutes": round((time.time() - t0) / 60, 1)}
            print(json.dumps(record), flush=True)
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
        acc, outcomes = accuracy(model, test, tokenizer, specials, device, judge, args)
        summary[name] = {"accuracy": acc, "problems": len(test), "outcomes": outcomes}
        print(json.dumps({"test": name, "accuracy": acc, "problems": len(test)}), flush=True)
    json.dump({"init_from": args.init_from, "best_step": best_ck["step"], "best_probe": best, "args": vars(args),
               "summary": summary}, open(os.path.join(args.output_dir, "eval.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
