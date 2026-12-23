"""Static-cache task decoders preserving the reference reasoning policy.

Unlike the free-text demo, task DEFER uses a single row-major fallback cell.
Prompt prefill, anchor histories, structural masking, and termination match
task_decode.decode(free_rows=True). Allocation and graph capture are separate
from each request, whose prefill and scheduling are included by the caller.
"""
from __future__ import annotations

import torch

from .graph_decode import StaticCausalDecoder, StaticLatticeDecoder, _sample
from .task_decode import prefill, select
from .task_schedule import TaskSchedule


@torch.no_grad()
def load_prefix(decoder, cache):
    n = cache.num_tokens
    if n >= decoder.trash:
        raise ValueError("prompt fills the lattice cache")
    decoder.valid.zero_()
    for k, v, source_k, source_v in zip(decoder.K, decoder.V, cache.keys, cache.values):
        k[:, :, :n].copy_(source_k)
        v[:, :, :n].copy_(source_v)
    decoder.slot_rows[:n].copy_(cache.key_rows)
    decoder.valid[:n] = True
    decoder.next_slot = n
    decoder.prefix_tokens = n


class TaskLatticeDecoder:
    def __init__(self, model, specials, *, graph=True, single_query_raster=False,
                 compact_slots=False, fast_prefill=False, fast_schedule=False, fused_rope=False,
                 skip_unused_entropy=False, batch_known_commits=False, bounded_cache=False,
                 fused_prefill=False, packed_inputs=False):
        self.model, self.specials, self.graph = model, specials, graph
        self.single_query_raster = single_query_raster
        self.compact_slots, self.fast_prefill = compact_slots, fast_prefill
        self.fast_schedule = fast_schedule
        self.fused_rope = fused_rope
        self.skip_unused_entropy = skip_unused_entropy
        self.batch_known_commits = batch_known_commits
        self.bounded_cache = bounded_cache
        self.fused_prefill = fused_prefill
        self.packed_inputs = packed_inputs
        self.handles, self.raster_handles = {}, {}

    def decoder_key(self, packed, context_rows=None):
        shape = tuple(packed.targets.shape)
        if not self.bounded_cache:
            return shape
        rows, cols = shape
        if context_rows is None or not 0 <= context_rows < rows:
            raise ValueError("bounded cache requires the supplied context-row count")
        # Inspect only supplied prompt tokens. Future content values and
        # row lengths never enter this bound; all future grid cells fit.
        prefix = packed.targets[:context_rows]
        void = self.model.void_token_id
        count = prefix.numel() if void is None else int((prefix != void).sum())
        width = rows - context_rows if self.compact_slots else rows
        bound = count + (rows - context_rows) * cols + width
        slots = min(rows * cols + width, ((bound + 127) // 128) * 128)
        return (*shape, slots - width)

    def prepare(self, packed, *, context_rows=None):
        shape = tuple(packed.targets.shape)
        key = self.decoder_key(packed, context_rows)
        active = None
        if self.compact_slots:
            if context_rows is None or not 0 <= context_rows < shape[0]:
                raise ValueError("compact slots require the supplied context-row count")
            active = shape[0] - context_rows
        if key not in self.handles:
            decoder_class = StaticLatticeDecoder
            if self.batch_known_commits:
                from .grouped_decode import GroupedLatticeDecoder
                decoder_class = GroupedLatticeDecoder
            dec = decoder_class(self.model, *shape, dtype=next(self.model.parameters()).dtype,
                                active=active, fused_rope=self.fused_rope,
                                cache_capacity=key[2] if self.bounded_cache else None,
                                packed_inputs=self.packed_inputs)
            if self.graph:
                dec.capture()
            self.handles[key] = dec
            if self.single_query_raster and shape not in self.raster_handles:
                raster = StaticLatticeDecoder(self.model, *shape,
                    dtype=next(self.model.parameters()).dtype, active=1, fused_rope=self.fused_rope,
                    packed_inputs=self.packed_inputs)
                if self.graph:
                    raster.capture()
                self.raster_handles[shape] = raster
        if active is not None and self.handles[key].width != active:
            raise ValueError("a packed shape cannot reuse different context-row counts")
        return self.handles[key]

    @torch.no_grad()
    def decode(self, packed, context_rows, *, policy, width, threshold=float("inf"),
               temperature=0.0, top_p=0.95, generator=None, collect=None, observer=None):
        if policy not in ("raster", "fixed", "defer"):
            raise ValueError(f"unsupported task policy: {policy}")
        single = (self.single_query_raster and policy == "raster" and
                  temperature == 0 and collect is None and observer is None)
        handles = self.raster_handles if single else self.handles
        key = tuple(packed.targets.shape) if single else self.decoder_key(packed, context_rows)
        dec = handles[key]
        grouped = self.batch_known_commits and not single
        state, cache = prefill(self.model, packed, context_rows,
                               fast_state=self.fast_prefill, cache_only=self.fast_prefill,
                               fused=self.fused_prefill)
        load_prefix(dec, cache)
        if self.fast_schedule and observer is None:
            state = TaskSchedule(state)
        ended = [False] * state.rows
        pending = ([], [])
        rounds = cells = fallback_rounds = 0
        while True:
            known_groups = []
            while True:
                given = [c for c in state.frontier() if c[1] == 0 or ended[c[0]]]
                if not given:
                    break
                values = [int(packed.targets[r, c]) if c == 0 else self.specials.void for r, c in given]
                real = [(coord, token) for coord, token in zip(given, values) if token != self.specials.void]
                # Keep each anchor's reference commit round. Known groups may
                # share a forward only with their original visibility masks.
                if real:
                    if pending[0]:
                        if grouped:
                            known_groups.append(pending)
                        else:
                            dec.round([], pending)
                    pending = ([c for c, _ in real], [t for _, t in real])
                state.commit(given, values)
            frontier = state.frontier()
            if not frontier:
                if grouped and known_groups:
                    dec.round_groups([], known_groups)
                break
            if single:
                frontier = frontier[:1]
            if grouped:
                logits = dec.round_groups(frontier, [*known_groups, pending]).clone()
            else:
                logits = dec.round(frontier, pending).clone()
            logits[:, [self.specials.bos, self.specials.sot, self.specials.void]] = float("-inf")
            if single or (self.skip_unused_entropy and policy != "defer" and collect is None and observer is None):
                entropy_h = [0.0] * len(frontier)
            else:
                probabilities = logits.softmax(-1)
                entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(-1)
                entropy_h = entropy.tolist()
            tokens_h = _sample(logits, temperature, top_p, generator).tolist()
            if collect is not None:
                collect.extend(entropy_h)
            chosen = select(policy, coords=frontier, entropy=entropy_h, width=width, threshold=threshold)
            if policy == "defer" and not any(e <= threshold for e in entropy_h):
                fallback_rounds += 1
            coords = [frontier[i] for i in chosen]
            values = [tokens_h[i] for i in chosen]
            if observer is not None:
                observer(state, frontier, logits, chosen)
            for (r, c), token in zip(coords, values):
                if token == self.specials.eol or c == state.cols - 1:
                    ended[r] = True
            state.commit(coords, values)
            pending = (coords, values)
            rounds += 1
            cells += len(chosen)
        if isinstance(state, TaskSchedule):
            state = state.materialize()
        return state, {"rounds": rounds, "cells": cells, "fallback_rounds": fallback_rounds}


class TaskARDecoder:
    def __init__(self, model, specials, *, graph=True, fused_rope=False, shared_rope=False):
        self.model, self.specials, self.graph = model, specials, graph
        self.fused_rope = fused_rope
        self.shared_rope = shared_rope
        self.handles = {}

    def prepare(self, capacity):
        if capacity not in self.handles:
            dec = StaticCausalDecoder(self.model, capacity, dtype=next(self.model.parameters()).dtype,
                                      fused_rope=self.fused_rope, shared_rope=self.shared_rope)
            if self.graph:
                dec.capture()
            self.handles[capacity] = dec
        return self.handles[capacity]

    @torch.no_grad()
    def decode(self, prompt, rows, max_tokens, *, capacity, temperature=0.0, top_p=0.95, generator=None):
        if capacity < len(prompt) + max_tokens + 3:
            raise ValueError("AR cache capacity is insufficient")
        dec = self.handles[capacity]
        logits = dec.prefill(torch.tensor([prompt], device=dec.device))
        out, ended = [], 0
        for _ in range(max_tokens):
            token = int(_sample(logits, temperature, top_p, generator))
            out.append(token)
            if token == self.specials.eol:
                ended += 1
                if ended == rows:
                    break
            logits = dec.step(token)
        return out
