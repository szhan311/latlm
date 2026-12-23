"""BF16 task decoding with FlashAttention and the original visibility rules.

Lattice masks need not be contiguous. Two K/V banks sorted by row preserve
the old/new commit distinction, with exact per-query row-window bounds.
"""
from __future__ import annotations

import torch
from flash_attn import flash_attn_with_kvcache

from .graph_decode import StaticCausalDecoder, StaticLatticeDecoder, _rope_tables, _rotate, _sample
from .task_decode import prefill, select
from .task_graph_decode import TaskARDecoder, load_prefix
from .task_schedule import TaskSchedule
from .grouped_decode import GroupedLatticeDecoder


def row_visibility_plan(valid, new, slot_rows, query_rows, real, commits, row_window):
    """Sort old/new cache banks by row; each visible row band is contiguous.

    Commit states read the old bank; query states read the bank including this
    round's commits. This requires two K/V gathers per layer, not one per query.
    """
    banks = torch.stack((valid, valid | new))
    batch = torch.cat((torch.zeros(commits, device=valid.device, dtype=torch.int32),
                       torch.ones(query_rows.numel() - commits, device=valid.device, dtype=torch.int32)))
    return _bank_plan(banks, slot_rows, query_rows, real, batch, row_window)


def _bank_plan(banks, slot_rows, query_rows, real, batch, row_window):
    size = slot_rows.numel()
    device = slot_rows.device
    positions = torch.arange(size, device=device)[None]
    keys = slot_rows[None] * (size + 1) + positions
    order = torch.where(banks, keys, (size + 1) ** 2 + positions).argsort(dim=-1)
    visible = banks[batch.long()]
    if row_window is None:
        ends = visible.sum(-1, dtype=torch.int32)
        starts = torch.zeros_like(ends)
    else:
        ends = (visible & ((slot_rows[None] <= query_rows[:, None]) | ~real[:, None])).sum(-1, dtype=torch.int32)
        starts = (visible & (slot_rows[None] < query_rows[:, None] - row_window + 1) & real[:, None]).sum(-1, dtype=torch.int32)
    return order, batch, starts, ends


def grouped_row_visibility_plan(valid, new, slot_rows, query_rows, real,
                                commit_groups, slot_groups, row_window):
    width = commit_groups.numel()
    groups = torch.arange(width + 1, device=valid.device)
    banks = valid[None] | (new[None] & (slot_groups[None] < groups[:, None]))
    batch = torch.cat((commit_groups.to(torch.int32),
                       torch.full((query_rows.numel()-width,), width, device=valid.device, dtype=torch.int32)))
    return _bank_plan(banks, slot_rows, query_rows, real, batch, row_window)


def packed_flash_attention(q, k, v, order, batch, starts, ends, *, fused_gather=False,
                           bank_capacity=None):
    """q=(1,H,Q,D), k/v=(1,H,L,D), row-sorted banks shared by queries."""
    queries = q[0].transpose(0, 1)[:, None].contiguous()
    if fused_gather:
        from .fused_kv import gather_kv_banks
        keys, values = gather_kv_banks(k, v, order, capacity=bank_capacity)
    else:
        keys = k[0].transpose(0, 1)[order].contiguous()
        values = v[0].transpose(0, 1)[order].contiguous()
        if bank_capacity is not None and bank_capacity != keys.shape[1]:
            if bank_capacity < keys.shape[1]:
                raise ValueError('bank capacity cannot truncate source rows')
            padded = [torch.empty(keys.shape[0], bank_capacity, *keys.shape[2:],
                                  dtype=keys.dtype, device=keys.device) for _ in range(2)]
            for target, original in zip(padded, (keys, values)):
                target[:, :original.shape[1]].copy_(original)
            keys, values = padded
    attended = flash_attn_with_kvcache(queries, keys, values, cache_seqlens=ends,
                                      cache_batch_idx=batch, cache_leftpad=starts, causal=False)
    return attended[:, 0].transpose(0, 1)[None]


class FlashLatticeDecoder(StaticLatticeDecoder):
    def __init__(self, *args, fused_gather=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.fused_gather = fused_gather

    def _visibility_plan(self, new, coords, real):
        return row_visibility_plan(self.valid, new, self.slot_rows, coords[:, 0],
                                   real, self.width, self.model.row_window)

    def _forward(self):
        model, C, Q, L = self.model, self.width, self.width, self.slots
        x = model.query_embedding.view(1, 1, -1) + model.feature_projection(
            torch.cat((self.c_feats, self.q_feats), dim=1).to(model.feature_projection.weight.dtype))
        bias = model.token_embedding(self.c_tokens)[None]
        coords = torch.cat((self.c_coords, self.q_coords))
        cos, sin = _rope_tables(coords, self.head_dim, self.base, torch.float32, self.device)
        new = torch.zeros(L, dtype=torch.bool, device=self.device)
        new.index_put_((self.c_slots,), self.c_real)
        self.slot_rows.index_put_((self.c_slots,), self.c_coords[:, 0])
        plan = self._visibility_plan(new, coords, torch.cat((self.c_real, self.q_real)))
        H, D = self.n_heads, self.head_dim
        for index, layer in enumerate(self.layers):
            att = layer.attention
            h = layer.attention_norm(x)
            d = att.qkv.out_features // 3
            both = att.qkv(torch.cat((h, h[:, :C] + bias), dim=1))
            q = both[:, :C + Q, :d].view(1, C + Q, H, D).transpose(1, 2)
            q = self.rotate(q, cos, sin)
            k_new = both[:, C + Q:, d:2*d].view(1, C, H, D).transpose(1, 2)
            k_new = self.rotate(k_new, cos[:, :, :C], sin[:, :, :C])
            v_new = both[:, C + Q:, 2*d:].view(1, C, H, D).transpose(1, 2)
            self.K[index].index_copy_(2, self.c_slots, k_new.to(self.dtype))
            self.V[index].index_copy_(2, self.c_slots, v_new.to(self.dtype))
            # FlashAttention uses the nominal bank extent to choose its
            # reduction geometry, even when cache_seqlens is smaller. Keep
            # that extent unchanged when bounding physical K/V storage;
            # only the copied bank prefix is visible through starts/ends.
            attended = packed_flash_attention(q.to(self.dtype), self.K[index], self.V[index], *plan,
                                               fused_gather=self.fused_gather,
                                               bank_capacity=self.rows*self.cols+self.width)
            x = x + att.out(attended.transpose(1, 2).reshape(1, C + Q, H * D))
            x = x + layer.ffn(layer.ffn_norm(x))
        self.valid.index_put_((self.c_slots,), self.c_real)
        return model.lm_head(model.final_norm(x[:, C:]))[0].float()


class FlashGroupedLatticeDecoder(GroupedLatticeDecoder, FlashLatticeDecoder):
    """Causally batch known groups only when there is more than one group.

    An extra captured graph shares all K/V and input buffers with the usual
    two-bank path. The latter still serves ordinary prediction rounds.
    Multiple banks preserve both group visibility and arbitrary row windows.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._grouped_forward = False
        self.grouped_graph = self.grouped_out = None

    def _visibility_plan(self, new, coords, real):
        if not self._grouped_forward:
            return super()._visibility_plan(new, coords, real)
        self.slot_groups.index_copy_(0, self.c_slots, self.c_groups)
        return grouped_row_visibility_plan(self.valid, new, self.slot_rows,
            coords[:, 0], real, self.c_groups, self.slot_groups, self.model.row_window)

    @torch.no_grad()
    def capture(self):
        super().capture()
        graph, out = self.graph, self.out
        self._grouped_forward = True
        try:
            super().capture()
            self.grouped_graph, self.grouped_out = self.graph, self.out
        finally:
            self.graph, self.out = graph, out
            self._grouped_forward = False

    @torch.no_grad()
    def round_groups(self, frontier, groups):
        groups = [(cells, values) for cells, values in groups if cells or values]
        grouped = len(groups) > 1 and sum(len(c) for c, _ in groups) <= self.width
        graph, out, mode = self.graph, self.out, self._grouped_forward
        if grouped:
            self._grouped_forward = True
            self.graph, self.out = self.grouped_graph, self.grouped_out
        try:
            return super().round_groups(frontier, groups)
        finally:
            self.graph, self.out, self._grouped_forward = graph, out, mode


class FlashCausalDecoder(StaticCausalDecoder):
    def _forward(self):
        model = self.model
        x = model.embed(self.tok)
        lengths = (self.pos + 1).to(torch.int32)
        tables = self._rope_tables() if self.shared_rope else None
        for index, block in enumerate(model.blocks):
            q, k, v = block.qkv(block.norm1(x)).chunk(3, dim=-1)
            shape = (1, 1, self.heads, self.head_dim)
            q = self._rope(q.view(shape).transpose(1, 2), tables)
            k = self._rope(k.view(shape).transpose(1, 2), tables)
            v = v.view(shape).transpose(1, 2)
            self.K[index].index_copy_(2, self.pos, k.to(self.dtype))
            self.V[index].index_copy_(2, self.pos, v.to(self.dtype))
            attended = flash_attn_with_kvcache(q.to(self.dtype).transpose(1, 2),
                self.K[index].transpose(1, 2), self.V[index].transpose(1, 2),
                cache_seqlens=lengths, causal=False)
            x = x + block.proj(attended.reshape(1, 1, -1))
            x = x + block.down(torch.nn.functional.gelu(block.up(block.norm2(x))))
        self.pos.add_(1)
        return model.head(model.norm(x))[:, -1].float()


class TaskFlashARDecoder(TaskARDecoder):
    def prepare(self, capacity):
        if capacity not in self.handles:
            dec = FlashCausalDecoder(self.model, capacity, dtype=next(self.model.parameters()).dtype,
                                    fused_rope=self.fused_rope, shared_rope=self.shared_rope)
            if self.graph:
                dec.capture()
            self.handles[capacity] = dec
        return self.handles[capacity]


class TaskFlashLatticeDecoder:
    def __init__(self, model, specials, *, graph=True, fast_prefill=False, fast_schedule=False,
                 fused_rope=False, fused_gather=False, bounded_cache=False,
                 fused_prefill=False, packed_inputs=False, batch_known_commits=False):
        self.model, self.specials, self.graph = model, specials, graph
        self.fast_prefill = fast_prefill
        self.fast_schedule = fast_schedule
        self.fused_rope = fused_rope
        self.fused_gather = fused_gather
        self.bounded_cache = bounded_cache
        self.fused_prefill = fused_prefill
        self.packed_inputs = packed_inputs
        self.batch_known_commits = batch_known_commits
        self.handles, self.raster_handles = {}, {}

    def decoder_key(self, packed, context_rows=None):
        shape = tuple(packed.targets.shape)
        if not self.bounded_cache:
            return shape
        rows, cols = shape
        if context_rows is None or not 0 <= context_rows < rows:
            raise ValueError('bounded cache requires the supplied context-row count')
        outputs = int(packed.content_mask.any(dim=1).sum())
        prefix = packed.targets[:context_rows]
        void = self.model.void_token_id
        count = prefix.numel() if void is None else int((prefix != void).sum())
        bound = count + (rows - context_rows) * cols + outputs
        slots = min(rows * cols + outputs, ((bound + 127) // 128) * 128)
        return (*shape, slots - outputs)

    def prepare(self, packed, *, context_rows=None):
        shape = tuple(packed.targets.shape)
        key = self.decoder_key(packed, context_rows)
        if key not in self.handles:
            outputs = int(packed.content_mask.any(dim=1).sum())
            for handles, active in ((self.handles, outputs), (self.raster_handles, 1)):
                decoder_class = (FlashGroupedLatticeDecoder if self.batch_known_commits and
                                 handles is self.handles else FlashLatticeDecoder)
                dec = decoder_class(self.model, *shape, dtype=next(self.model.parameters()).dtype,
                                         active=active, fused_rope=self.fused_rope,
                                         fused_gather=self.fused_gather,
                                         cache_capacity=key[2] if self.bounded_cache else None,
                                         packed_inputs=self.packed_inputs)
                if self.graph:
                    dec.capture()
                handles[key] = dec
        return self.handles[key]

    @torch.no_grad()
    def decode(self, packed, context_rows, *, policy, width, threshold=float("inf"),
               temperature=0., top_p=.95, generator=None, collect=None, observer=None):
        if policy not in ("raster", "fixed", "defer"):
            raise ValueError(policy)
        if policy == "raster" and (collect is not None or observer is not None or temperature != 0):
            raise ValueError("The single-query raster path supports greedy task evaluation without a full-frontier observer")
        handles = self.raster_handles if policy == "raster" else self.handles
        dec = handles[self.decoder_key(packed, context_rows)]
        grouped = self.batch_known_commits and policy != 'raster'
        state, cache = prefill(self.model, packed, context_rows,
                               fast_state=self.fast_prefill, cache_only=self.fast_prefill,
                               fused=self.fused_prefill)
        load_prefix(dec, cache)
        if self.fast_schedule and observer is None:
            state = TaskSchedule(state)
        ended, pending = [False] * state.rows, ([], [])
        rounds = cells = fallback_rounds = 0
        while True:
            known_groups = []
            while True:
                given = [c for c in state.frontier() if c[1] == 0 or ended[c[0]]]
                if not given:
                    break
                values = [int(packed.targets[r, c]) if c == 0 else self.specials.void for r, c in given]
                real = [(c, t) for c, t in zip(given, values) if t != self.specials.void]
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
            scored = frontier[:1] if policy == "raster" else frontier
            logits = (dec.round_groups(scored, [*known_groups, pending]) if grouped else
                      dec.round(scored, pending)).clone()
            logits[:, [self.specials.bos, self.specials.sot, self.specials.void]] = float("-inf")
            entropy_h = [0.] * len(scored)
            if policy == "defer" or collect is not None:
                probabilities = logits.softmax(-1)
                entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(-1)
                entropy_h = entropy.tolist()
            tokens_h = _sample(logits, temperature, top_p, generator).tolist()
            if collect is not None:
                collect.extend(entropy_h)
            chosen = select(policy, coords=scored, entropy=entropy_h, width=width, threshold=threshold)
            if policy == "defer" and not any(e <= threshold for e in entropy_h):
                fallback_rounds += 1
            coords, values = [scored[i] for i in chosen], [tokens_h[i] for i in chosen]
            if observer is not None:
                observer(state, scored, logits, chosen)
            for (r, c), token in zip(coords, values):
                if token == self.specials.eol or c == state.cols - 1:
                    ended[r] = True
            state.commit(coords, values); pending = (coords, values)
            rounds += 1; cells += len(chosen)
        if isinstance(state, TaskSchedule):
            state = state.materialize()
        return state, {"rounds": rounds, "cells": cells, "fallback_rounds": fallback_rounds}
