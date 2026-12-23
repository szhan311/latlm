"""Reveal probe (P0-3a): does the lattice *read* the previous row's result, or
does it recompute it?

At a dependent row's source cell -- the cell that must restate the result of
the row above -- score the frontier once under three teacher-forced histories
that differ only in the previous row's result cell:

  absent   the previous row is committed up to, but not including, its result
           (this is exactly the LCLM-order predicament: the source cell is legal
           because its left and upper neighbours are committed, yet the value it
           needs has not been produced);
  present  the previous row is committed in full, result included;
  wrong    the previous row is committed in full, but the result cell holds a
           different admissible value.

If the model reads, p(true) rises from absent to present and, under wrong, mass
moves onto the planted value. If it recomputes from the prompt, all three look
alike. The frozen gate threshold answers a second question: would the gate have
refused this cell under each history? A diagnostic that uses the reference to
build histories; not a decoding method.

  python -m latlm.reveal_probe --checkpoint runs/state/checkpoint.pt \
      --threshold-file runs/state/calibration.json \
      --task state --states 8 --state-mode chain --depths 32 --examples 32 \
      --example-offset 10000 --output runs/reveal_state_d32.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch

from .pretraining import StructuralTokens
from .stage1 import Stage1ExperimentConfig, _load_tokenizer


def cell_of(tokenizer, packed, row, anchor_word, value, start_col=1):
    """Column of the single-token `value` that follows the first cell decoding
    to `anchor_word` in `row`; None if the row does not contain it."""
    toks = [tokenizer.decode([int(packed.targets[row, c])]).strip() for c in range(packed.targets.shape[1])]
    try:
        a = next(c for c in range(start_col, len(toks)) if toks[c] == anchor_word)
    except StopIteration:
        return None
    return next((c for c in range(a + 1, len(toks)) if toks[c] == str(value)), None)


def probe_points(ex, tokenizer, packed, context_rows, task):
    """(predecessor row, result col, successor row, source col, true value,
    admissible wrong value) for every dependent successor row."""
    points = []
    if task == "state":
        anchors, n_states = ("reach", "at"), len(ex.tables[0])
        for i in range(1, len(ex.steps)):
            if ex.source_steps[i] is None:
                continue
            pred, succ = context_rows + ex.source_steps[i], context_rows + i
            true = ex.inputs[i]
            assert ex.outputs[ex.source_steps[i]] == true
            wrong = (true + 1 + random.Random(i).randrange(n_states - 1)) % n_states
            points.append((pred, cell_of(tokenizer, packed, pred, anchors[0], true),
                           succ, cell_of(tokenizer, packed, succ, anchors[1], true), true, wrong))
    else:  # dial: "Event k: from X, ... makes Y."
        previous = None
        for i, (dependent, given, _) in enumerate(ex.spec):
            import re
            m = re.search(r"makes (\d+)\.$", ex.steps[i])
            result = int(m[1])
            if dependent and previous is not None:
                pred, succ = context_rows + i - 1, context_rows + i
                true = previous
                wrong = true + 1 if true < 30 else true - 1
                points.append((pred, cell_of(tokenizer, packed, pred, "makes", true),
                               succ, cell_of(tokenizer, packed, succ, "from", true), true, wrong))
            previous = result
    # The answer row is a dependent successor too: its number restates the last
    # step's result. It was the one cell type the first probes skipped, and on
    # state it is where a loosened gate loses its accuracy (log 131).
    last = context_rows + len(ex.steps) - 1
    answer_row = context_rows + len(ex.steps)
    if task == "state":
        true = ex.outputs[-1]
        wrong = (true + 1 + random.Random(999).randrange(len(ex.tables[0]) - 1)) % len(ex.tables[0])
        points.append((last, cell_of(tokenizer, packed, last, "reach", true),
                       answer_row, cell_of(tokenizer, packed, answer_row, "Answer", true), true, wrong))
    else:
        import re
        true = int(re.search(r"makes (\d+)\.$", ex.steps[-1])[1])
        wrong = true + 1 if true < 30 else true - 1
        points.append((last, cell_of(tokenizer, packed, last, "makes", true),
                       answer_row, cell_of(tokenizer, packed, answer_row, "with", true), true, wrong))
    return [p for p in points if p[1] is not None and p[3] is not None]


def commit_cells(model, state, cache, packed, cells, override=None):
    """Teacher-force the set `cells` from the reference, with an optional
    {(r, c): token} override. Returns the new cache.

    `state.commit` checks precedence against the state *before* the batch, so
    a batch may not contain a cell and its own left or upper neighbour. Cells
    on one anti-diagonal (equal r + c) never depend on each other, and their
    neighbours lie on the previous anti-diagonal, so committing anti-diagonal
    by anti-diagonal is legal for any set closed under left/up -- which every
    history built here is."""
    cells = set(cells)
    if not cells:
        return cache
    for d in range(min(r + c for r, c in cells), max(r + c for r, c in cells) + 1):
        batch = sorted(rc for rc in cells if rc[0] + rc[1] == d)
        if not batch:
            continue
        values = [override[rc] if override and rc in override else int(packed.targets[rc]) for rc in batch]
        state.commit(batch, values)
        cache = model.append_committed(cache, state, batch, values)
    return cache


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--threshold-file", required=True, help="frozen gate calibration for this checkpoint")
    p.add_argument("--task", choices=("state", "dial"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer-name", default="tokenizers/tasks")
    p.add_argument("--examples", type=int, default=32)
    p.add_argument("--example-offset", type=int, default=10000)
    p.add_argument("--split", choices=("validation", "test"), default="test",
                   help="use validation to choose a gate threshold from the probe, so test probes never pick it")
    p.add_argument("--rows-per-example", type=int, default=4, help="dependent rows probed per example, evenly spaced")
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--context-rows", type=int, default=9)
    p.add_argument("--depths", type=int, nargs="+", default=[32])
    p.add_argument("--density", type=float, default=1.0)
    p.add_argument("--kind", default="choice")
    p.add_argument("--forks", type=int, nargs="+", default=[3])
    from .state_transition import add_arguments
    add_arguments(p)
    args = p.parse_args()

    from .reasoning_trace_eval import examples as make_examples, render_example
    from .model import FrontierCoupledTransformer
    from .task_decode import prefill

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = _load_tokenizer(Stage1ExperimentConfig(tokenizer_name=args.tokenizer_name, local_files_only=True))
    specials = StructuralTokens.from_tokenizer(tokenizer)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    settings = ck.get("experiment_config", {})
    model = FrontierCoupledTransformer.from_checkpoint(ck, specials, device, row_window=settings.get("row_window", 6))
    del ck
    model.eval()
    threshold = json.loads(Path(args.threshold_file).read_text())["threshold"]

    ns = SimpleNamespace(**vars(args), running_mode="dependent", value_limit=30, max_delta=6)
    records = []
    for ex in make_examples(ns):
        packed = render_example(ex, tokenizer, specials, args.cols, args.context_rows, "token_clauses")
        points = probe_points(ex, tokenizer, packed, args.context_rows, args.task)
        if not points:
            continue
        answer_row = args.context_rows + len(ex.steps)
        steps_only = [pt for pt in points if pt[2] != answer_row]
        answer_pt = [pt for pt in points if pt[2] == answer_row]
        step = max(1, len(steps_only) // args.rows_per_example)
        chosen = steps_only[::step][:args.rows_per_example] + answer_pt  # answer row always probed
        base_state, base_cache = prefill(model, packed, args.context_rows)
        rows, cols = packed.targets.shape
        for pred, c_res, succ, c_src, true, wrong in chosen:
            role = "answer" if succ == answer_row else "step"
            assert c_src < c_res, "source must precede result for the absent history to be legal"
            before = [(r, c) for r in range(args.context_rows, pred) for c in range(cols)]
            pred_head = [(pred, c) for c in range(0, c_res)]
            pred_tail = [(pred, c) for c in range(c_res, cols)]
            succ_head = [(succ, c) for c in range(0, c_src)]
            # Token ids come from the rendered grid, never from encode(str(n)):
            # in this tokenizer a number inside a row is " 4" (id 880), while
            # encode("4") is a different token (id 23). The planted wrong value
            # keeps the grid token's surface convention.
            t_true = int(packed.targets[succ, c_src])
            t_res = int(packed.targets[pred, c_res])
            assert tokenizer.decode([t_true]).strip() == str(true) == tokenizer.decode([t_res]).strip()
            wrong_ids = tokenizer.encode(tokenizer.decode([t_res]).replace(str(true), str(wrong)), add_special_tokens=False)
            assert len(wrong_ids) == 1, (true, wrong, wrong_ids)
            t_wrong = wrong_ids[0]
            # `absent` above is generous: it leaves only the result cell empty, so
            # the predecessor's operator ("applies F", "gives away 3") is visible
            # and a one-step recompute is possible. Under the fixed policy the
            # frontier is an anti-diagonal: when (succ, c_src) becomes legal, row r
            # has only columns < succ + c_src - r committed, so the predecessor
            # stops one cell past its own source and every row above is cut too.
            # `absent_frontier` is that history -- what LCLM-order actually sees.
            D = succ + c_src
            frontier_hist = [(r, c) for r in range(args.context_rows, succ) for c in range(cols) if r + c < D]
            # `absent_shallow`: the gate's typical state when it is holding a row.
            # Every row above the predecessor is complete, but the predecessor has
            # only reached the column that makes the successor's cell legal -- it
            # has not written its own source, let alone its result. The most recent
            # complete result on the grid is then the row two above's.
            shallow_head = [(pred, c) for c in range(0, c_src + 1)]
            # `absent_anchor`: the predecessor committed through its own source
            # anchor word ("at" / "from") -- it has announced that its source
            # comes next but not written it. In the T=0.0082 state decode every
            # wrongly committed answer cell was committed in exactly this state
            # (last step row through column 6), after 40-113 rounds at entropy
            # >= 2; passing traces never dipped below threshold. Rows above complete.
            anchor_word = "at" if args.task == "state" else "from"
            pred_toks = [tokenizer.decode([int(packed.targets[pred, c])]).strip() for c in range(cols)]
            c_anchor = next((c for c in range(1, c_res) if pred_toks[c] == anchor_word), None)
            # Legality needs (pred, c_src) committed, so the extent is at least c_src;
            # for step rows this degenerates to the shallow history, for the
            # answer row it is the column-6 state above.
            anchor_head = [(pred, c) for c in range(0, max(c_anchor or 0, c_src) + 1)]
            # The value the model would copy if it reads "the most recent result":
            # the row above the predecessor's result, located the same way.
            prev_word = "reach" if args.task == "state" else "makes"
            prev_toks = [tokenizer.decode([int(packed.targets[pred - 1, c])]).strip() for c in range(cols)]
            t_prev = None
            if pred - 1 >= args.context_rows and prev_word in prev_toks:
                a = prev_toks.index(prev_word)
                c_prev = next((c for c in range(a + 1, cols) if prev_toks[c].isdigit()), None)
                if c_prev is not None:
                    t_prev = int(packed.targets[pred - 1, c_prev])
            out = {}
            for name, tail, override in (("absent", [], None), ("absent_shallow", None, None),
                                         ("absent_anchor", None, None), ("absent_frontier", None, None),
                                         ("present", pred_tail, None), ("wrong", pred_tail, {(pred, c_res): t_wrong})):
                state, cache = base_state.clone(), base_cache
                if name == "absent_frontier":
                    cache = commit_cells(model, state, cache, packed, frontier_hist)
                elif name in ("absent_shallow", "absent_anchor"):
                    cache = commit_cells(model, state, cache, packed, before)
                    cache = commit_cells(model, state, cache, packed, shallow_head if name == "absent_shallow" else anchor_head)
                else:
                    cache = commit_cells(model, state, cache, packed, before)
                    cache = commit_cells(model, state, cache, packed, pred_head)
                    if tail:
                        cache = commit_cells(model, state, cache, packed, tail, override)
                cache = commit_cells(model, state, cache, packed, succ_head)
                scores = model.score_frontier(state, cache=cache)
                idx = scores.coords.index((succ, c_src))
                logits = scores.logits[idx].float()
                # Match the evaluation decode exactly: under free rows it masks the
                # structural tokens before the softmax, and the gate's entropy is
                # computed on that masked distribution. Without this the probe
                # over-states entropy wherever the model puts mass on <void>, which
                # is precisely the answer row -- the last row of the document.
                logits[[specials.bos, specials.sot, specials.void]] = float("-inf")
                prob = logits.softmax(-1)
                ent = float(-(prob * prob.clamp_min(1e-9).log()).sum())
                top = int(logits.argmax())
                out[name] = {"p_true": float(prob[t_true]), "p_wrong": float(prob[t_wrong]),
                             "p_prev": float(prob[t_prev]) if t_prev is not None else None,
                             "argmax_prev": (top == t_prev) if t_prev is not None else None,
                             "argmax_true": top == t_true, "argmax_token": tokenizer.decode([top]),
                             "entropy": ent, "gate_refuses": bool(ent > threshold)}
            records.append({"item_id": getattr(ex, "item_id", None), "depth": getattr(ex, "depth", None),
                            "role": role, "pred_row": pred, "succ_row": succ, "true": true, "wrong": wrong, **out})

    def mean(key, cond):
        vals = [r[cond][key] for r in records]
        return sum(vals) / len(vals) if vals else None
    summary = {cond: {k: mean(k, cond) for k in ("p_true", "p_wrong", "argmax_true", "entropy", "gate_refuses")}
               for cond in ("absent", "absent_shallow", "absent_anchor", "absent_frontier", "present", "wrong")}
    summary["n_probes"] = len(records)
    summary["threshold"] = threshold
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"args": vars(args), "summary": summary, "records": records}, indent=1))
    for cond, s in summary.items():
        if isinstance(s, dict):
            print(f"{cond:<8} p_true={s['p_true']:.3f} argmax_true={s['argmax_true']:.3f} "
                  f"p_wrong={s['p_wrong']:.3f} entropy={s['entropy']:.3f} gate_refuses={s['gate_refuses']:.3f}")
    print(f"n_probes={len(records)} threshold={threshold:.3g}")


if __name__ == "__main__":
    main()
