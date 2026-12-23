"""Matched ordinary-text scoring and generation on the optimized task cores.

The same schedule, mask, threshold and fallback serve teacher-forced content
BPB and free generation. Only committed token values change. The row count
and column capacity are fixed experiment inputs, never inferred from targets.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .graph_decode import StaticCausalDecoder, StaticLatticeDecoder, _sample
from .lattice import ProductLatticeState
from .task_decode import cache_from_state, select
from .task_graph_decode import load_prefix
from .task_schedule import TaskSchedule


@dataclass
class TextResult:
    rows: list[list[int]]
    ended: list[bool]
    rounds: int
    cells: int
    content_tokens: int
    capped_rows: int
    nll: float
    fallback_rounds: int = 0
    state: ProductLatticeState | None = None


def blank_grid(rows, cols, specials):
    from .lattice import PackedLattice
    targets = torch.full((rows, cols), specials.void, dtype=torch.long)
    targets[:, 0] = specials.sot; targets[0, 0] = specials.bos
    return PackedLattice(targets, torch.zeros_like(targets, dtype=torch.bool),
                         specials.bos, specials.sot, specials.eol, specials.void)


class TextLatticeDecoder:
    def __init__(self, model, specials, *, rows=6, cols=66, flash=True, graph=True, optimized=True):
        self.model, self.specials = model, specials
        self.rows, self.cols = rows, cols
        self.blank = blank_grid(rows, cols, specials)
        cls = StaticLatticeDecoder
        extra = {}
        if flash:
            from .task_flash_decode import FlashLatticeDecoder
            cls = FlashLatticeDecoder; extra["fused_gather"] = optimized
        self.cores = {}
        for key, active in (("raster", 1), ("frontier", rows)):
            core = cls(model, rows, cols, dtype=next(model.parameters()).dtype, active=active,
                       fused_rope=optimized, **extra)
            if graph: core.capture()
            self.cores[key] = core

    @torch.no_grad()
    def decode(self, seed, *, policy, width=6, threshold=float("inf"), delay=8,
               temperature=1., top_p=.95, generator=None, teacher=None, collect=None):
        if policy not in ("raster", "fixed", "defer", "stagger"):
            raise ValueError(policy)
        if len(seed) >= self.cols - 1 or any(t in (self.specials.bos, self.specials.sot, self.specials.eol, self.specials.void) for t in seed):
            raise ValueError("seed must contain content only and leave room for continuation")
        state = ProductLatticeState.empty(self.rows, self.cols)
        state.commit([(0, 0)], [self.specials.bos])
        for c, token in enumerate(seed, 1): state.commit([(0, c)], [token])
        for r in range(1, self.rows): state.commit([(r, 0)], [self.specials.sot])
        cache = cache_from_state(self.model, self.blank, state)
        core = self.cores["raster" if policy == "raster" else "frontier"]
        load_prefix(core, cache)
        cursor = TaskSchedule(state)
        ended, capped = [False] * self.rows, [False] * self.rows
        pending = ([], [])
        rounds = cells = fallback = 0
        nll = 0.
        while True:
            given = [c for c in cursor.frontier() if ended[c[0]] or capped[c[0]]]
            while given:
                cursor.commit(given, [self.specials.void] * len(given))
                given = [c for c in cursor.frontier() if ended[c[0]] or capped[c[0]]]
            frontier = cursor.frontier()
            if not frontier: break
            if policy == "raster": frontier = frontier[:1]
            raw = core.round(frontier, pending).clone()
            logits = raw.clone()
            logits[:, [self.specials.bos, self.specials.sot, self.specials.void]] = float("-inf")
            entropy = [0.] * len(frontier)
            if policy == "defer" or collect is not None:
                p = logits.softmax(-1)
                entropy = (-(p * p.clamp_min(1e-9).log()).sum(-1)).tolist()
            if collect is not None: collect.extend(entropy)
            if policy == "stagger":
                chosen = [i for i,(r,c) in enumerate(frontier) if r == 0 or c > 1 or ended[r-1] or capped[r-1]
                          or cursor.lengths[r-1] > min(c + delay, self.cols-1)][:width]
                chosen = chosen or [0]
            else:
                chosen = select(policy, coords=frontier, entropy=entropy, width=width, threshold=threshold)
            if policy == "defer" and not any(e <= threshold for e in entropy): fallback += 1
            coords = [frontier[i] for i in chosen]
            if teacher is None:
                tokens = _sample(logits, temperature, top_p, generator).tolist()
                values = [tokens[i] for i in chosen]
            else:
                values = [int(teacher.targets[r,c]) for r,c in coords]
                if any(t == self.specials.void for t in values):
                    raise AssertionError("unended teacher row exposed padding")
                logp = raw.log_softmax(-1)
                scored = [(i,t) for i,t in zip(chosen,values) if t != self.specials.eol]
                if scored:
                    nll -= float(logp[[i for i,_ in scored], [t for _,t in scored]].sum())
            for (r,c),token in zip(coords,values):
                if token == self.specials.eol: ended[r] = True
                elif c == self.cols - 1: capped[r] = True
            cursor.commit(coords, values); pending = (coords, values)
            cells += len(chosen); rounds += 1
        state = cursor.materialize()
        rows = []
        for row in state.token_ids.tolist():
            tokens = []
            for token in row[1:]:
                if token in (self.specials.eol,self.specials.void): break
                tokens.append(token)
            rows.append(tokens)
        return TextResult(rows, ended, rounds, cells, sum(map(len,rows))-len(seed), sum(capped), nll, fallback, state)


class TextARDecoder:
    def __init__(self, model, specials, *, rows=6, cols=66, flash=True, graph=True, optimized=True):
        self.model, self.specials = model, specials
        self.rows, self.cols = rows, cols
        capacity = ((2 + rows * (cols-1) + 127) // 128) * 128
        cls = StaticCausalDecoder
        if flash:
            from .task_flash_decode import FlashCausalDecoder
            cls = FlashCausalDecoder
        self.core = cls(model, capacity, dtype=next(model.parameters()).dtype, fused_rope=optimized)
        if graph: self.core.capture()

    @torch.no_grad()
    def decode(self, seed, *, temperature=1., top_p=.95, generator=None, teacher=None):
        core = self.core; sp = self.specials
        logits = core.prefill(torch.tensor([[sp.bos,sp.sot,*seed]],device=core.device))
        truth = None
        if teacher is not None:
            truth = []
            for r,row in enumerate(teacher.unpack_lines()):
                truth.extend(row[len(seed):] if r == 0 else row)
                truth.append(sp.eol)
        limit = self.rows * (self.cols-1) - len(seed)
        rows, ended, cells, nll = [list(seed)], [], 0, 0.
        content = 0
        for index in range(limit):
            if truth is None:
                masked = logits.clone(); masked[..., [sp.bos,sp.sot,sp.void]] = float("-inf")
                token = int(_sample(masked,temperature,top_p,generator))
            else:
                token = truth[index]
                if token != sp.eol: nll -= float(logits.log_softmax(-1)[0,token])
            cells += 1
            if token == sp.eol:
                ended.append(True)
                if len(ended) == self.rows: break
                rows.append([])
            else:
                rows[-1].append(token); content += 1
            if index+1 < limit: logits = core.step(token)
        if len(ended) < len(rows): ended.append(False)
        return TextResult(rows,ended,cells,cells,content,int(not ended[-1]),nll)
