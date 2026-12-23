"""Fine-tune LatLM on line-structured reasoning tasks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import build_compact_batch
from .objectives import LossWeights, latlm_loss
from .model import FrontierCoupledTransformer
from .pretraining import StructuralTokens
from .task_layout import render
from .stage1 import Stage1ExperimentConfig, _load_tokenizer


def collate(items, row_window, drop_void=None, *, column_scale=None, row_scale=None):
    return build_compact_batch([example for example, _ in items], row_window=row_window,
                               drop_void=drop_void, column_scale=column_scale,
                               row_scale=row_scale)


@torch.no_grad()
def evaluate(model, dataset, device, row_window, batch_size=8, limit=256):
    model.eval()
    total = count = 0.0
    for start in range(0, min(len(dataset), limit), batch_size):
        items = [dataset[i] for i in range(start, min(start + batch_size, limit, len(dataset)))]
        batch = collate(items, row_window, model.void_token_id,
                        column_scale=model.column_scale, row_scale=model.row_scale).to(device)
        logits = model(batch)
        loss = F.cross_entropy(
            logits.float().transpose(1, 2), batch.targets,
            ignore_index=-100, reduction="none",
        )
        mask = batch.is_query & batch.valid & batch.content_targets
        total += float((loss * mask).sum())
        count += int(mask.sum())
    model.train()
    return {"reasoning_nll": total / max(count, 1), "cells": int(count)}



@torch.no_grad()
def reasoning_accuracy(model, problems, tokenizer, specials, *, context_rows,
                       limit=48, judge=None):
    """Free-running accuracy on held-out deductions.

    Match the free-row evaluation protocol. In multi-answer tasks, a valid
    alternative can have a different token length from the reference, so
    supplying reference row endings can even reject a correct deduction.
    """

    from .task_decode import answer_text, decode, prefill, structural_mask

    model.eval()
    hits = 0
    for example, packed in problems[:limit]:
        prefix = prefill(model, packed, context_rows)
        state, _ = decode(model, prefix, packed, structural_mask(packed, specials),
                          policy="raster", width=1, threshold=float("inf"),
                          free_rows=True, specials=specials)
        if judge is not None:
            from .task_decode import rows_text
            hits += judge(example, rows_text(state, tokenizer, specials, context_rows))
        else:
            hits += answer_text(state, tokenizer, specials, state.rows - 1) == \
                example.answer.strip()
    model.train()
    return hits / len(problems[:limit])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", required=True)
    parser.add_argument("--output-dir", default="runs/task")
    parser.add_argument("--tokenizer-name", default="tokenizers/tasks")
    parser.add_argument("--cols", type=int, default=64)
    parser.add_argument("--context-rows", type=int, default=9)
    parser.add_argument("--row-window", type=int, default=6)
    parser.add_argument("--supervise-rules", action="store_true")
    parser.add_argument("--train-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    from .state_transition import add_arguments
    add_arguments(parser)
    from .digit_carry import add_arguments as add_carry_arguments
    add_carry_arguments(parser)
    parser.add_argument("--train-examples", type=int, default=None, help="limit generated training examples")
    parser.add_argument("--depths", type=int, nargs="+", default=None, help="chain lengths (running/arith/dial; default 3..8)")
    parser.add_argument("--arith-mode", choices=("mixed",), default=None, help="arith: train on the mixed-structure problems instead of the dependent/independent alternation")
    parser.add_argument("--arith-dep", type=float, default=0.6, help="arith mixed: probability that a row needs the previous result")
    parser.add_argument("--arith-choice", type=float, default=0.0, help="arith mixed: probability that an independent row is a free choice")
    parser.add_argument("--value-limit", type=int, default=None, help="running totals: cap on the running value (default 30)")
    parser.add_argument("--max-delta", type=int, default=None, help="running totals: largest step (default 6)")
    parser.add_argument("--density", type=float, default=0.5, help="dial task: dependence density")
    parser.add_argument("--kind", choices=("computable", "choice"), default="choice", help="dial task")
    parser.add_argument("--forks", type=int, nargs="+", default=[1], help="dial choice: unreadable branch points per problem")
    parser.add_argument("--filter", choices=("operand", "prefix"), default="operand",
                        help="with --respect-dependence: block only the dependence-carrying cells (operand), "
                             "or the whole row prefix up to them (prefix, the running-total runs' rule)")
    parser.add_argument("--respect-dependence", action="store_true",
                        help="sample only commit orders in which a row's opening number waits for the row above's <eol>")
    parser.add_argument("--schedules", nargs="+", default=["row", "lclm"],
                        help="commit orders sampled during fine-tuning. The "
                             "default keeps only chain-respecting orders; the "
                             "full pretraining mixture adds column/diagonal/"
                             "random, whose supervision of a conclusion before "
                             "its premise is exactly what teaches the model to "
                             "stay predictable under premature commits")
    parser.add_argument("--task", choices=("arith", "running", "dial", "list", "records", "state", "carry"), required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = _load_tokenizer(
        Stage1ExperimentConfig(tokenizer_name=args.tokenizer_name, local_files_only=True)
    )
    specials = StructuralTokens.from_tokenizer(tokenizer)

    checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=False)
    model = FrontierCoupledTransformer.from_checkpoint(checkpoint, specials, device, row_window=args.row_window)
    if len(tokenizer) != checkpoint["model_config"]["vocab_size"]:
        raise ValueError(
            f"tokenizer has {len(tokenizer)} tokens but the checkpoint expects "
            f"{checkpoint['model_config']['vocab_size']}"
        )

    judge = None  # task-specific correctness for the probe; default: answer row matches the reference (set by dial/list)
    depth_kw = {"depths": tuple(args.depths)} if getattr(args, "depths", None) else {}
    run_kw = {k: v for k, v in (("value_limit", getattr(args, "value_limit", None)), ("max_delta", getattr(args, "max_delta", None))) if v}
    if args.task in ("state", "carry"):
        if args.task == "state":
            from .state_transition import StateDataset as Dataset, task_iterator, judge
        else:
            from .digit_carry import CarryDataset as Dataset, task_iterator, judge
        iter_task = task_iterator(args)
        render_task = render
        if args.row_window < args.context_rows + max(args.depths or (2, 4, 8, 16)) + 1:
            raise ValueError("state/carry tasks require the full prompt visible at every solution row; increase --row-window")
    elif args.task == "arith":
        from .arith_chain import ArithDataset as Dataset, iter_arith
        iter_task = lambda split, n=None: iter_arith(split, n, mode=args.arith_mode, dep=args.arith_dep, choice=args.arith_choice, **depth_kw)  # noqa: E731
        render_task = render  # same (question, steps, answer) layout
        if args.arith_mode == "mixed" and args.arith_choice > 0:
            from .trace_scoring import score_rows  # free choices: the reference answer is one of several
            judge = lambda ex, rows: score_rows(ex, rows, "arith")["full_trace_correct"]  # noqa: E731
    elif args.task == "running":
        from .running_state import RunningDataset as Dataset, dependency_prefix, iter_running
        iter_task = lambda split, n=None: iter_running(split, n, **depth_kw, **run_kw)  # noqa: E731
        render_task = render
    elif args.task == "dial":
        from .dial import DialDataset as Dataset, dependency_prefix, iter_dial, judge
        iter_task = lambda split, n=None: iter_dial(split, n, density=args.density, kind=args.kind,  # noqa: E731
                                                    forks=tuple(args.forks), **depth_kw)
        render_task = render
    elif args.task == "list":
        from .list_batch import ListDataset as Dataset, dependency_prefix, iter_list as iter_task, judge
        render_task = render
    elif args.task == "records":
        from .records import RecordsDataset as Dataset, dependency_prefix, iter_records as iter_task, judge
        render_task = render
    else:
        Dataset, iter_task, render_task = render

    shared = dict(cols=args.cols, context_rows=args.context_rows,
                  supervise_rules=args.supervise_rules,
                  schedules=tuple(args.schedules))
    if args.respect_dependence:
        if args.task not in ("running", "dial", "list", "records"):
            raise ValueError("--respect-dependence is not defined for this task")
        if args.filter == "prefix":
            def prefix_rule(ex, packed, tokenizer, specials, _inner=dependency_prefix):
                out = {}
                for r, v in _inner(ex, packed, tokenizer, specials).items():
                    if isinstance(v, tuple) and len(v) == 3:
                        out[r] = (v[0], 1, v[2])
                    elif isinstance(v, tuple):
                        out[r] = (v[0], 1, v[1])
                    else:
                        out[r] = (r - 1, 1, v)
                return out
            shared["dependency"] = prefix_rule
        else:
            shared["dependency"] = dependency_prefix
    train = Dataset(list(iter_task("train", args.train_examples)), tokenizer, specials,
                    seed=args.seed, **shared)
    valid = Dataset(list(iter_task("validation")), tokenizer, specials,
                    seed=args.seed + 1, **shared)
    print(json.dumps({"train": len(train), "validation": len(valid)}), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=0.01)
    # `boundary` is not an auxiliary head: it is the loss WEIGHT on line-start
    # cells (column 1). Zeroing it removed every line start from the loss, so
    # the model never learned the one position that requires retrieval —
    # teacher-forced accuracy was 94.5% mid-line and 0.0% at line starts, and
    # free decoding died at every row. Pretraining uses 4.0 for these cells.
    weights = LossWeights(boundary=4.0)
    probes = []
    for example in iter_task("validation", 200):
        rendered = render_task(example, tokenizer, specials, cols=args.cols,
                               context_rows=args.context_rows)
        if rendered is not None:
            probes.append((example, rendered))
        if len(probes) == 16:
            break
    before = evaluate(model, valid, device, args.row_window)
    before["accuracy"] = reasoning_accuracy(model, probes, tokenizer, specials, context_rows=args.context_rows, judge=judge)
    print(json.dumps({"validation_before": before}), flush=True)

    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)
    history = []
    # 14k examples against a 482M model overfits within a couple of epochs, so
    # the checkpoint worth keeping is the best one, not the last.
    best = before["accuracy"]
    model.train()
    for step in range(1, args.train_steps + 1):
        picks = torch.randint(len(train), (args.batch_size,), generator=generator).tolist()
        batch = collate([train[i] for i in picks], args.row_window, model.void_token_id,
                        column_scale=model.column_scale, row_scale=model.row_scale).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss = latlm_loss(model(batch), batch, weights, eol_token_id=specials.eol)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.log_every == 0 or step == args.train_steps:
            record = {"step": step, "train_nll": float(loss.detach()),
                      **evaluate(model, valid, device, args.row_window),
                      "accuracy": reasoning_accuracy(
                          model, probes, tokenizer, specials,
                          context_rows=args.context_rows, judge=judge)}
            history.append(record)
            print(json.dumps(record), flush=True)
            if record["accuracy"] >= best:
                best = record["accuracy"]
                torch.save(
                    {"format_version": 1, "model": model.state_dict(),
                     "model_config": checkpoint["model_config"], "step": step,
                     "accuracy": best,
                     "experiment_config": {
                         "task_args": vars(args),
                         "row_window": args.row_window,
                         "cols": args.cols, "context_rows": args.context_rows,
                         "column_scale": model.column_scale,
                         "row_scale": model.row_scale, "coordinate_version": 1,
                         "drop_void": model.void_token_id is not None}},
                    directory / "best.pt",
                )

    torch.save(
        {"format_version": 1, "model": model.state_dict(),
         "model_config": checkpoint["model_config"], "step": args.train_steps,
         "experiment_config": {"row_window": args.row_window,
                               "task_args": vars(args),
                               "cols": args.cols, "context_rows": args.context_rows,
                               "column_scale": model.column_scale,
                               "row_scale": model.row_scale, "coordinate_version": 1,
                         "drop_void": model.void_token_id is not None}},
        directory / "checkpoint.pt",
    )
    (directory / "report.json").write_text(json.dumps(
        {"before": before, "best_accuracy": best, "history": history,
         "args": vars(args)}, indent=2))
    print(json.dumps({"output": str(directory), "final": history[-1]}), flush=True)


if __name__ == "__main__":
    main()
