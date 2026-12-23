"""Held-out NLL by position within the line, under each model's conditioning.

A waterfall can predict the first token before the previous line has
ended. This scores the same held-out windows as latlm.gap and bins
every content token by its position within its line (1st, 2nd-4th, 5th and
later), for

  ar        the causal twin on its own layout
  lclm      native LCLM under its own layout (thread = line)
  row       LatLM under row-major conditioning (sequential)
  diagonal  LatLM under the fixed waterfall (every frontier cell each round)
  gate      LatLM under a teacher-forced entropy gate: each round the frontier
            is scored, cells whose entropy is at most eta are committed (up to
            K in row-major order, first row-major cell if none passes), and the
            *reference* token is committed, so the NLL of each cell is measured
            at the history the gate would have given it.  Also records rounds,
            cells per round, and how many rounds each cell was held.

Row 1 of a window is sequential under every schedule, so the bins are also
reported for rows 2+ alone.  eta is the q-quantile of the frontier entropies
of the diagonal schedule on calibration windows drawn from a disjoint slice
of the held-out documents.

  python -m latlm.boundary_nll --policies ar lclm row diagonal --output runs/boundary/static.json
  python -m latlm.boundary_nll --policies gate --quantile 0.9 --output runs/boundary/gate_q0.9.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import build_compact_batch
from .gap import ar_sequence, lclm_layout, load_ar, load_lattice, raster_example
from .lattice import ProductLatticeState
from .memmap_corpus import MemmapLatticeCorpus
from .pretraining import StructuralTokens
from .task_decode import structural_mask
from .stage1 import Stage1ExperimentConfig, _load_tokenizer

BINS = ((1, 1), (2, 4), (5, 10 ** 6))


def bin_of(position):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= position <= hi:
            return i
    raise ValueError(position)


DUMP = None  # list to receive per-token records when --dump is set


class Tally:
    """nll / bytes / count per (bin, rows2plus) plus schedule statistics."""

    def __init__(self, tokenizer, name=""):
        self.tokenizer, self.cache, self.name, self.doc = tokenizer, {}, name, 0
        self.nll = defaultdict(float); self.bytes = defaultdict(float); self.count = defaultdict(int)
        self.held = defaultdict(int); self.docs = 0; self.rounds = 0; self.cells = 0; self.fallback = 0

    def add(self, row, position, token, nll, held=0):
        tok = int(token)
        if tok not in self.cache:
            self.cache[tok] = len(self.tokenizer.decode([tok]).encode("utf-8"))
        if DUMP is not None:
            DUMP.append({"policy": self.name, "doc": self.doc, "row": row, "pos": position, "token": tok,
                         "text": self.tokenizer.decode([tok]), "nll": float(nll), "held": int(held)})
        for scope in ("all",) + (("rows2plus",) if row >= 1 else ()):
            key = (scope, bin_of(position))
            self.nll[key] += float(nll); self.bytes[key] += self.cache[tok]; self.count[key] += 1
            self.held[key] += int(held > 0)

    def report(self):
        out = {}
        for scope in ("all", "rows2plus"):
            for b, (lo, hi) in enumerate(BINS):
                k = (scope, b)
                if self.count[k]:
                    out[f"{scope}/pos{lo}" + ("" if lo == hi else f"-{min(hi, 99)}" if hi < 10 ** 6 else "+")] = {
                        "tokens": self.count[k], "nats_per_token": self.nll[k] / self.count[k],
                        "bpb": self.nll[k] / (self.bytes[k] * math.log(2)),
                        "held_fraction": self.held[k] / self.count[k]}
            tot = sum(self.nll[(scope, b)] for b in range(len(BINS)))
            byt = sum(self.bytes[(scope, b)] for b in range(len(BINS)))
            if byt:
                out[f"{scope}/total_bpb"] = tot / (byt * math.log(2))
        if self.docs:
            out.update(docs=self.docs, mean_rounds=self.rounds / self.docs, cells_per_round=self.cells / max(self.rounds, 1),
                       fallback_fraction=self.fallback / max(self.rounds, 1))
        return out


def line_positions(packed):
    """(row, col) -> 1-based content position within the row."""
    pos = {}
    for r in range(packed.targets.shape[0]):
        k = 0
        for c in range(packed.targets.shape[1]):
            if bool(packed.content_mask[r, c]):
                k += 1; pos[(r, c)] = k
    return pos


@torch.no_grad()
def score_static(model, packed_docs, schedule, tokenizer, device, seed, batch_size=16):
    tally = Tally(tokenizer, schedule)
    gen = torch.Generator().manual_seed(seed + 1)
    examples = [raster_example(pk, gen, schedule) for pk in packed_docs]
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        batch = build_compact_batch(chunk, column_scale=model.column_scale, drop_void=model.void_token_id,
                                    row_scale=model.row_scale, row_window=model.row_window).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(batch)
        losses = F.cross_entropy(logits.float().transpose(1, 2), batch.targets, ignore_index=-100, reduction="none")
        content = batch.is_query & batch.valid & batch.content_targets
        for i, ex in enumerate(chunk):
            pos = line_positions(packed_docs[start + i]); tally.doc = start + i
            for j in content[i].nonzero().flatten().tolist():
                r, c = batch.coords[i, j].tolist()
                tally.add(r, pos[(r, c)], batch.targets[i, j], losses[i, j])
    return tally.report()


@torch.no_grad()
def score_ar_positions(model, packed_docs, specials, tokenizer, device, batch_size=16):
    tally = Tally(tokenizer, "ar")
    seqs = [ar_sequence(pk, specials) for pk in packed_docs]
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start:start + batch_size]
        width = max(len(t) for t, _ in chunk)
        padded = torch.zeros((len(chunk), width), dtype=torch.long)
        for i, (t, _) in enumerate(chunk):
            padded[i, :len(t)] = torch.tensor(t)
        padded = padded.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(padded[:, :-1])
        losses = F.cross_entropy(logits.float().transpose(1, 2), padded[:, 1:], reduction="none").cpu()
        for i, (t, flags) in enumerate(chunk):
            row, k = 0, 0; tally.doc = start + i
            for j in range(1, len(t)):  # target position j is predicted from prefix t[:j]
                if flags[j]:
                    k += 1; tally.add(row, k, t[j], losses[i, j - 1])
                elif t[j] == specials.eol:
                    row += 1; k = 0
    return tally.report()


@torch.no_grad()
def score_lclm_positions(model, packed_docs, specials, config, tokenizer, device, batch_size=16):
    tally = Tally(tokenizer, "lclm")
    layouts = [(lclm_layout(pk, specials, config), pk) for pk in packed_docs]
    from .lclm_layout import compile_doc
    for start in range(0, len(layouts), batch_size):
        chunk = layouts[start:start + batch_size]
        width = max(len(t) for (t, _, _, _), _ in chunk)
        tokens = torch.zeros(len(chunk), width, dtype=torch.long); targets = torch.zeros(len(chunk), width, dtype=torch.long)
        rope = torch.zeros(len(chunk), width, dtype=torch.long)
        for i, ((t, y, r, k), _) in enumerate(chunk):
            n = len(t); tokens[i, :n] = torch.tensor(t); targets[i, :n] = torch.tensor(y).clamp_min(0); rope[i, :n] = torch.tensor(r)
        logits = model(tokens.to(device), rope.to(device))
        losses = F.cross_entropy(logits.float().transpose(1, 2), targets.to(device), reduction="none").cpu()
        for i, ((t, y, r, keep), pk) in enumerate(chunk):
            tally.doc = start + i
            lines = [list(line) for line in pk.unpack_lines() if len(line)]
            lay = compile_doc(lines, bos=specials.bos, sot=specials.sot, sot_tail=specials.void, eot=specials.eol,
                              stride=config["rope_stride"], warmup_threshold=config["warmup_threshold"])
            seen = defaultdict(int)
            for j, kk in enumerate(keep):
                if kk:
                    line = lay.thread[j]; seen[line] += 1
                    tally.add(line, seen[line], y[j], losses[i, j])
    return tally.report()


@torch.no_grad()
def gate_decode(model, packed, specials, *, threshold, width, collect=None, tally=None, pos=None, stagger=0):
    """Teacher-forced decode of one window under the entropy gate (or the fixed
    waterfall when threshold is +inf and width is unbounded).  ``stagger`` s > 0
    is a structural deferral rule for line starts: a row may not begin until the
    row above has committed s cells more than the waterfall requires (or has
    ended), so the first tokens of a line see more of the line before them at
    the cost of a deeper pipeline."""
    structural = structural_mask(packed, specials)
    rows, cols = packed.targets.shape
    state = ProductLatticeState.empty(rows, cols)
    given = lambda: [c for c in state.frontier() if structural[c]]  # noqa: E731
    while given():
        g = given(); state.commit(g, [int(packed.targets[r, c]) for r, c in g])
    if not state.committed.any():  # seed the grid with its first cell, unscored, as training does
        state.commit([(0, 0)], [int(packed.targets[0, 0])])
    cache = model.build_cache(state)
    rounds = cells = fallback = 0
    first_seen = {}
    while True:
        g = given()
        while g:
            state.commit(g, [int(packed.targets[r, c]) for r, c in g])
            cache = model.append_committed(cache, state, g, [int(packed.targets[r, c]) for r, c in g])
            g = given()
        frontier = state.frontier()
        if not frontier:
            break
        scores = model.score_frontier(state, cache=cache)
        logits = scores.logits.float()
        logp = logits.log_softmax(-1)
        entropy = -(logp.exp() * logp).sum(-1)
        if collect is not None:
            collect.extend(entropy.tolist())
        order = sorted(range(len(scores.coords)), key=lambda i: scores.coords[i])
        if stagger:
            def allowed(i):
                r, c = scores.coords[i]
                if r == 0 or c > 1:
                    return True
                above_ended = bool(state.committed[r - 1].all()) or any(
                    int(packed.targets[r - 1, cc]) == specials.eol and bool(state.committed[r - 1, cc]) for cc in range(cols))
                return above_ended or bool(state.committed[r - 1, min(c + stagger, cols - 1)])
            order_ok = [i for i in order if allowed(i)]
        else:
            order_ok = order
        chosen = [i for i in order_ok if float(entropy[i]) <= threshold][:width]
        if not chosen:
            chosen = (order_ok or order)[:1]; fallback += 1
        coords = [scores.coords[i] for i in chosen]
        values = [int(packed.targets[r, c]) for r, c in coords]
        for i in order:
            first_seen.setdefault(scores.coords[i], rounds)
        if tally is not None:
            for i, (r, c), v in zip(chosen, coords, values):
                tally.add(r, pos[(r, c)], v, -float(logp[i, v]), held=rounds - first_seen[(r, c)])
        state.commit(coords, values)
        cache = model.append_committed(cache, state, coords, values)
        rounds += 1; cells += len(coords)
    return rounds, cells, fallback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lattice", default="runs/stage1")
    p.add_argument("--ar", default="runs/ar_baseline")
    p.add_argument("--lclm", default="runs/lclm")
    p.add_argument("--corpus", default="data/tokenized")  # the corpus the models trained on and Table 1 scored
    p.add_argument("--policies", nargs="+", choices=("ar", "lclm", "row", "diagonal", "gate", "fixed", "stagger"), required=True)
    p.add_argument("--stagger", type=int, nargs="+", default=(4, 8, 16), help="stagger policy: extra cells the row above must lead by before a row starts")
    p.add_argument("--n-docs", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20260821)
    p.add_argument("--width", type=int, default=6)
    p.add_argument("--quantile", type=float, default=None, help="gate: entropy quantile of the fixed waterfall on calibration windows")
    p.add_argument("--calibration-docs", type=int, default=64)
    p.add_argument("--output", required=True)
    p.add_argument("--dump", default=None, help="write per-token records (policy, doc, row, pos, token, nll) to this jsonl")
    args = p.parse_args()
    global DUMP
    DUMP = [] if args.dump else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = _load_tokenizer(Stage1ExperimentConfig(tokenizer_name="tokenizers/base", local_files_only=True))
    specials = StructuralTokens.from_tokenizer(tokenizer)
    corpus = MemmapLatticeCorpus(args.corpus, rows=6, specials=specials, document_range=(0.98, 1.0))
    gen = torch.Generator().manual_seed(args.seed)
    packed_docs = [corpus.sample_packed(gen) for _ in range(args.n_docs)]  # the Table 1 windows
    result = {"args": vars(args), "policies": {}}
    lattice = None
    if any(pol in args.policies for pol in ("row", "diagonal", "gate", "fixed", "stagger")):
        lattice, step, _ = load_lattice(args.lattice, device, specials)
        result["lattice_step"] = step
    if "ar" in args.policies:
        ar, astep, _ = load_ar(args.ar, len(tokenizer), device)
        result["policies"]["ar"] = score_ar_positions(ar, packed_docs, specials, tokenizer, device); del ar
    if "lclm" in args.policies:
        ck = torch.load(Path(args.lclm) / "checkpoint.pt", map_location="cpu", weights_only=False, mmap=True)
        cfg = ck["config"]; del ck
        lclm, _, _ = load_ar(args.lclm, len(tokenizer), device)
        result["policies"]["lclm"] = score_lclm_positions(lclm, packed_docs, specials, cfg, tokenizer, device); del lclm
    for schedule in ("row", "diagonal"):
        if schedule in args.policies:
            result["policies"][schedule] = score_static(lattice, packed_docs, schedule, tokenizer, device, args.seed)
    if "fixed" in args.policies or "gate" in args.policies or "stagger" in args.policies:
        threshold = float("inf")
        if "gate" in args.policies or ("stagger" in args.policies and args.quantile is not None):
            cal_corpus = MemmapLatticeCorpus(args.corpus, rows=6, specials=specials, document_range=(0.96, 0.98))
            cal_gen = torch.Generator().manual_seed(args.seed + 7)
            entropies = []
            for _ in range(args.calibration_docs):
                gate_decode(lattice, cal_corpus.sample_packed(cal_gen), specials, threshold=float("inf"), width=10 ** 6, collect=entropies)
            threshold = float(np.quantile(np.array(entropies), args.quantile))
            result["threshold"] = threshold; result["calibration_entropies"] = len(entropies)
        jobs = [(n, float("inf") if n == "fixed" else threshold, 10 ** 6 if n == "fixed" else args.width, 0)
                for n in ("fixed", "gate") if n in args.policies]
        if "stagger" in args.policies:
            for st in args.stagger:  # waterfall + line-start stagger; with --quantile also gate + stagger
                jobs.append((f"stagger{st}", float("inf"), 10 ** 6, st))
                if args.quantile is not None:
                    jobs.append((f"gate_stagger{st}", threshold, args.width, st))
        for name, thr, wid, st in jobs:
            tally = Tally(tokenizer, name)
            for doc_index, pk in enumerate(packed_docs):
                tally.doc = doc_index
                r, c, f = gate_decode(lattice, pk, specials, threshold=thr, width=wid, tally=tally, pos=line_positions(pk), stagger=st)
                tally.docs += 1; tally.rounds += r; tally.cells += c; tally.fallback += f
            result["policies"][name] = tally.report()
            json.dump(result, open(args.output, "w"), indent=2)
    json.dump(result, open(args.output, "w"), indent=2)
    if DUMP is not None:
        with open(args.dump, "w") as f:
            for rec in DUMP:
                f.write(json.dumps(rec) + "\n")
    for name, rep in result["policies"].items():
        keys = [k for k in rep if k.startswith("rows2plus/pos")]
        print(name, {k.split("/")[1]: round(rep[k]["bpb"], 4) for k in keys}, {k: round(v, 3) for k, v in rep.items() if k in ("mean_rounds", "cells_per_round", "fallback_fraction")})


if __name__ == "__main__":
    main()
