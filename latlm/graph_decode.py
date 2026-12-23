"""Free-running lattice decoding: one fused pass per round, static K/V,
CUDA graphs -- the decode loop with the launch overhead taken out.

The reference loop (`scratch_viewer.decode_trace`, `model.score_frontier` +
`append_committed`) spends a round on two 24-layer passes -- score the
frontier, then append the chosen cells' keys and values -- and, since the
round must read the sampled tokens back to know which rows ended, the CPU
cannot run ahead: every kernel launch of both passes sits on the critical
path (27 ms/round at 482M for a forward whose arithmetic takes ~2 ms).
Two changes remove that:

* **Fuse the append into the next round's pass.** A committed cell's key
  needs its token, which is only known after sampling; but by the time the
  next frontier is scored the token is known, so the previous round's
  cells and the current queries go through the layers together. The
  cells' keys are written into the cache at each layer before that
  layer's attention, so the queries see them; the cells themselves attend
  only to what was cached before them. Same numbers as the two-pass loop
  (tested), half the passes.
* **Static shapes.** Queries padded to `rows` slots, commits to `rows`
  slots, keys and values in preallocated buffers with a validity mask
  instead of a growing concatenation. With every tensor at a fixed
  address the whole pass captures into one CUDA graph and replays as a
  single launch.

`StaticCausalDecoder` gives the AR twin the same treatment (static cache +
graph), so a wall-clock comparison is between equally engineered paths.
"""

from __future__ import annotations

import contextlib

import torch

from itertools import groupby

from .data import compact_features
from .lattice import ProductLatticeState


def _rope_tables(coords: torch.Tensor, head_dim: int, base: float, dtype, device):
    """cos/sin for the 2-D rotary over a full head: row axis on the first
    half of the head, column axis on the second, each interleaved even/odd
    as `_apply_axis_rope` does. Shapes (1, 1, n, head_dim // 2)."""
    axis = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(0, axis, 2, device=device, dtype=torch.float32) / axis))
    angles = coords.float()[:, :, None] * inv[None, None, :]          # (n, 2, axis/2)
    angles = torch.cat((angles[:, 0], angles[:, 1]), dim=-1)           # (n, head_dim/2)
    return angles.cos().to(dtype)[None, None], angles.sin().to(dtype)[None, None]


def _rotate(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even, odd = t[..., 0::2], t[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def _sample(logits: torch.Tensor, temperature: float, top_p: float, generator) -> torch.Tensor:
    """Greedy at temperature 0, else nucleus sampling; scratch_viewer's rule."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    scaled = (logits / temperature).softmax(dim=-1)
    ordered, index = scaled.sort(dim=-1, descending=True)
    keep = ordered.cumsum(dim=-1) - ordered <= top_p
    keep[..., 0] = True
    filtered = torch.zeros_like(scaled).scatter(-1, index, ordered * keep)
    return torch.multinomial(filtered / filtered.sum(-1, keepdim=True), 1, generator=generator).squeeze(-1)


def _autocast(model, dtype):
    """Autocast only when the weights are not already in `dtype`: under
    autocast every replay re-casts every weight matrix (fp32 read + bf16
    write per layer), which at 482M costs more than the forward itself.
    Cast the model once (`model.to(torch.bfloat16)`) for decoding."""
    device = next(model.parameters()).device
    if dtype == torch.float32 or device.type != "cuda" or next(model.parameters()).dtype == dtype:
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=dtype, cache_enabled=False)


class StaticLatticeDecoder:
    """Compact-layout lattice decoding, one pass per round, fixed shapes.

    Buffers: per layer K/V of shape (1, H, L, D) with L = rows*cols + rows;
    the last `rows` slots are scratch that padded commit entries write into
    and that are never valid. Inputs live in fixed device tensors, filled
    from pinned host mirrors each round.
    """

    def __init__(self, model, rows: int, cols: int, dtype=torch.float32, active: int | None = None,
                 fused_rope=False, cache_capacity: int | None = None, packed_inputs=False):
        """`rows` x `cols` is the whole grid (for rolling rows, the document
        height); `active` caps the frontier -- the number of rows in progress
        -- and sizes the per-round slots (default: every row). `cache_capacity`
        bounds stored cells independently of logical coordinates; scratch
        slots are added separately. It must cover every possible commitment."""
        self.model, self.rows, self.cols, self.dtype = model, rows, cols, dtype
        self.packed_inputs = packed_inputs
        self.input_transfer = None
        if fused_rope:
            from .fused_rope import fused_rotate
            self.rotate = fused_rotate
        else:
            self.rotate = _rotate
        self.device = model.device
        self.layers = list(model.layers)
        att = self.layers[0].attention
        self.n_heads, self.head_dim, self.base = att.n_heads, att.head_dim, att.rope_base
        n = active or rows
        self.width = n
        capacity = rows * cols if cache_capacity is None else cache_capacity
        if not isinstance(capacity, int) or not 0 < capacity <= rows * cols:
            raise ValueError("cache capacity must fit the logical grid")
        self.slots = capacity + n
        self.trash = capacity
        dev, feat = self.device, model.feature_projection.in_features
        self.K = [torch.zeros(1, self.n_heads, self.slots, self.head_dim, dtype=dtype, device=dev)
                  for _ in self.layers]
        self.V = [torch.zeros_like(k) for k in self.K]
        self.valid = torch.zeros(self.slots, dtype=torch.bool, device=dev)
        self.slot_rows = torch.zeros(self.slots, dtype=torch.long, device=dev)  # row of each cached cell (row window)
        self.q_coords = torch.zeros(n, 2, dtype=torch.long, device=dev)
        self.q_feats = torch.zeros(1, n, feat, device=dev)
        self.q_real = torch.zeros(n, dtype=torch.bool, device=dev)
        self.c_coords = torch.zeros(n, 2, dtype=torch.long, device=dev)
        self.c_feats = torch.zeros(1, n, feat, device=dev)
        self.c_tokens = torch.zeros(n, dtype=torch.long, device=dev)
        self.c_slots = torch.arange(self.trash, self.trash + n, device=dev)
        self.c_real = torch.zeros(n, dtype=torch.bool, device=dev)
        pin = dev.type == "cuda"
        host = lambda t: torch.empty_like(t, device="cpu", pin_memory=pin)  # noqa: E731
        self.h = {name: host(getattr(self, name)) for name in
                  ("q_coords", "q_feats", "q_real", "c_coords", "c_feats", "c_tokens", "c_slots", "c_real")}
        self.next_slot = 0
        self.graph = None
        self.out = None
        # The host mirrors are copied to the device asynchronously; this event
        # marks when the copies have landed, so the next round does not
        # overwrite the pinned buffers while a copy is still reading them
        # (with a graph the CPU returns from a round in microseconds).
        self.copied = torch.cuda.Event() if pin else None

    def _prepare_input_transfer(self):
        # Lazy setup includes fields added by a decoder subclass. Graphs
        # capture the resulting stable views; eager calls use the same path.
        if self.packed_inputs and self.input_transfer is None:
            from .packed_inputs import PackedInputs
            self.input_transfer = PackedInputs(self, self.h)
            self.h = self.input_transfer.host_tensors

    @torch.no_grad()
    def seed(self, state: ProductLatticeState):
        """Start a decode from a committed state: replay its commit rounds
        through the fused pass itself (so a captured graph serves the seed
        too, at ~3.6 ms a round instead of the reference path's ~45 ms). The
        very first group may see its own keys, as `append_committed` allows,
        otherwise its attention rows would be empty."""
        self.valid.zero_()
        self.next_slot = 0
        for index, (_, group) in enumerate(groupby(state.committed_entries(), key=lambda e: e[2])):
            group = list(group)
            if len(group) > self.width:
                raise ValueError("a seed round holds more cells than the decoder's commit slots")
            if index == 0:
                self.valid[self.next_slot:self.next_slot + len(group)] = True
            self.round([], ([c for c, _, _ in group], [t for _, t, _ in group]))

    def _visibility_mask(self, C, Q, new):
        return torch.cat((self.valid[None].expand(C, self.slots),
                          (self.valid | new)[None].expand(Q, self.slots)))

    def _forward(self):
        model, C, Q, L = self.model, self.width, self.width, self.slots
        x = model.query_embedding.view(1, 1, -1) + model.feature_projection(
            torch.cat((self.c_feats, self.q_feats), dim=1).to(model.feature_projection.weight.dtype))  # (1, C+Q, d)
        bias = model.token_embedding(self.c_tokens)[None]                       # (1, C, d)
        coords = torch.cat((self.c_coords, self.q_coords))                      # (C+Q, 2)
        cos, sin = _rope_tables(coords, self.head_dim, self.base, torch.float32, self.device)
        new = torch.zeros(L, dtype=torch.bool, device=self.device)
        new.index_put_((self.c_slots,), self.c_real)
        self.slot_rows.index_put_((self.c_slots,), self.c_coords[:, 0])
        mask = self._visibility_mask(C, Q, new)
        if model.row_window is not None:
            # A cell sees `row_window` rows back (model._row_band); padded
            # rows keep every valid key so their attention rows stay finite.
            distance = coords[:, 0, None] - self.slot_rows[None, :]
            real = torch.cat((self.c_real, self.q_real))
            mask = mask & (((distance >= 0) & (distance < model.row_window)) | ~real[:, None])
        mask = mask[None, None]                                                 # (1, 1, C+Q, L)
        H, D = self.n_heads, self.head_dim
        for index, layer in enumerate(self.layers):
            att = layer.attention
            h = layer.attention_norm(x)
            d = att.qkv.out_features // 3
            both = att.qkv(torch.cat((h, h[:, :C] + bias), dim=1))             # (1, C+Q+C, 3d)
            q = both[:, : C + Q, :d].view(1, C + Q, H, D).transpose(1, 2)
            q = self.rotate(q, cos, sin)
            k_new = both[:, C + Q:, d:2 * d].view(1, C, H, D).transpose(1, 2)
            k_new = self.rotate(k_new, cos[:, :, :C], sin[:, :, :C])
            v_new = both[:, C + Q:, 2 * d:].view(1, C, H, D).transpose(1, 2)
            self.K[index].index_copy_(2, self.c_slots, k_new.to(self.dtype))
            self.V[index].index_copy_(2, self.c_slots, v_new.to(self.dtype))
            attended = torch.nn.functional.scaled_dot_product_attention(
                q.to(self.dtype), self.K[index], self.V[index], attn_mask=mask)
            x = x + att.out(attended.transpose(1, 2).reshape(1, C + Q, H * D))
            x = x + layer.ffn(layer.ffn_norm(x))
        self.valid.index_put_((self.c_slots,), self.c_real)
        return model.lm_head(model.final_norm(x[:, C:]))[0].float()          # (Q, vocab)

    def _run(self):
        with _autocast(self.model, self.dtype):
            return self._forward()

    @torch.no_grad()
    def capture(self):
        """Record the round as one CUDA graph (on a fresh decoder, before `seed`)."""
        self._prepare_input_transfer()
        # One visible key during warm-up and capture: with every key masked
        # the attention rows would be NaN, and NaN written into the scratch
        # slots poisons every later round through 0 * NaN in the softmax.
        self.valid[0] = True
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run()   # writes only into scratch slots: c_real is all False
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._run()
        self.valid.zero_()

    @torch.no_grad()
    def round(self, frontier, pending):
        """Logits for `frontier` (row-ordered coords) after committing
        `pending` = (coords, tokens) from the previous round. Returns the
        (len(frontier), vocab) logits."""
        if self.next_slot + len(pending[0]) > self.trash:
            raise ValueError("commits exceed the prepared cache capacity")
        self._prepare_input_transfer()
        h, rows, cols = self.h, self.rows, self.cols
        if self.copied is not None:
            self.copied.synchronize()
        h["q_coords"].zero_(); h["q_feats"].zero_(); h["q_real"].zero_()
        h["c_coords"].zero_(); h["c_feats"].zero_(); h["c_tokens"].zero_()
        h["c_slots"].copy_(torch.arange(self.trash, self.trash + self.width)); h["c_real"].zero_()
        n = len(frontier)
        if n > self.width or len(pending[0]) > self.width:
            raise ValueError("more frontier cells or commits than the decoder's slots")
        if n:
            h["q_coords"][:n] = torch.tensor(frontier)
            h["q_feats"][0, :n] = compact_features(rows, cols, frontier, self.model.column_scale, self.model.row_scale)
            h["q_real"][:n] = True
        coords, tokens = pending
        k = len(coords)
        if k:
            h["c_coords"][:k] = torch.tensor(coords)
            h["c_feats"][0, :k] = compact_features(rows, cols, coords, self.model.column_scale, self.model.row_scale)
            h["c_tokens"][:k] = torch.tensor(tokens)
            h["c_slots"][:k] = torch.arange(self.next_slot, self.next_slot + k)
            h["c_real"][:k] = True
            self.next_slot += k
        if self.input_transfer is None:
            for name, src in h.items():
                getattr(self, name).copy_(src, non_blocking=True)
        else:
            self.input_transfer.copy()
        if self.copied is not None:
            self.copied.record()
        if self.graph is not None:
            self.graph.replay()
            return self.out[:n]
        return self._run()[:n]


@torch.no_grad()
def decode_free_fused(
    model,
    specials,
    *,
    rows: int,
    cols: int,
    width: int,
    policy: str = "lclm",
    threshold: float = float("inf"),
    seed_tokens=(),
    temperature: float = 0.0,
    top_p: float = 0.95,
    generator: torch.Generator | None = None,
    dtype=torch.float32,
    graph: bool = False,
    on_round=None,
    decoder: StaticLatticeDecoder | None = None,
    trace: list | None = None,
    tokenizer=None,
    active_rows: int | None = None,
    reuse_queries: bool = False,
) -> tuple[ProductLatticeState, dict]:
    """The free-running decode loop (policies raster / lclm / defer, nucleus
    sampling, <eol> termination with void padding kept out of the cache) on
    the static one-pass decoder; identical to the reference path's numbers.
    Pass `decoder` (from a previous call's `stats["decoder"]`) to reuse its
    buffers and captured graph (allocation and capture are ~0.5 s of setup
    at 482M). With `trace` (a list) and `tokenizer`, every round appends the
    viewers' record: the grid so far, each frontier candidate's sampled
    token, entropy and whether it was committed, and the text.

    `reuse_queries` saves each layer's query state for the subsequent K/V
    commit instead of recomputing it. This reduces large-batch arithmetic;
    at batch one the extra gather/projection launches can cost more time.

    `active_rows` = rolling rows: `rows` is the document height, at most
    `active_rows` rows are in progress -- row r starts once row
    r - active_rows has ended -- so a slot freed by an <eol> is taken by
    the next row and the frontier stays full. Needs a model trained that
    way (stage1 --active-rows/--row-window/--row-scale 0)."""

    if model.void_token_id is None:
        raise ValueError("needs a void-free (drop_void) model")
    state = ProductLatticeState.empty(rows, cols)
    state.commit([(0, 0)], [specials.bos])
    for index, token in enumerate(seed_tokens, start=1):
        if index >= cols:
            break
        state.commit([(0, index)], [int(token)])
    for r in range(1, rows):
        state.commit([(r, 0)], [specials.sot])
    decoder_type = StaticLatticeDecoder
    if reuse_queries:
        from .reuse_decode import ReuseLatticeDecoder
        decoder_type = ReuseLatticeDecoder
        if decoder is not None and not isinstance(decoder, ReuseLatticeDecoder):
            raise ValueError("reuse_queries needs a ReuseLatticeDecoder handle")
    dec = decoder or decoder_type(model, rows, cols, dtype, active=active_rows)
    if graph and dec.graph is None:
        dec.capture()  # on fresh buffers; the seed below then replays the graph
    dec.seed(state)
    ended = [False] * rows
    pending: tuple[list, list] = ([], [])
    rounds = cells = 0
    while True:
        while True:
            given = [c for c in state.frontier() if ended[c[0]]]
            if not given:
                break
            state.commit(given, [specials.void] * len(given))
        frontier = sorted(state.frontier())
        if active_rows is not None:
            # a row is finished by its <eol>, or by running into the grid's last column
            frontier = [(r, c) for r, c in frontier if c != 1 or r < active_rows
                        or ended[r - active_rows] or bool(state.committed[r - active_rows, cols - 1])]
            if not frontier and not state.is_complete:
                raise RuntimeError("rolling constraint deadlocked: no legal cell outside blocked row starts")
        if not frontier:
            break
        logits = dec.round(frontier, pending)
        if on_round is not None:
            on_round(state, frontier, logits)
        # Structural tokens are placed by the state machine (<bos>/<sot> given,
        # <void> padded after <eol>), never generated: zero their probability
        # instead of relying on the model having learned not to emit them.
        logits = logits.clone()
        logits[:, [specials.bos, specials.sot, specials.void]] = float("-inf")
        probabilities = logits.softmax(dim=-1)
        entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(dim=-1)
        tokens = _sample(logits, temperature, top_p, generator)
        entropy_h, tokens_h = entropy.tolist(), tokens.tolist()  # the round's one sync
        order = list(range(len(frontier)))
        if policy == "raster":
            chosen = order[:1]
        elif policy == "lclm":
            chosen = order[:width]
        else:
            eligible = [i for i in order if entropy_h[i] <= threshold]
            chosen = (eligible or sorted(order, key=lambda i: entropy_h[i]))[:width]
        coords = [frontier[i] for i in chosen]
        values = [tokens_h[i] for i in chosen]
        for (r, _), value in zip(coords, values):
            if value == specials.eol:
                ended[r] = True
        state.commit(coords, values)
        pending = (coords, values)
        cells += len(chosen)
        rounds += 1
        if trace is not None:
            taken = set(chosen)
            grid = [[tokenizer.decode([int(state.token_ids[r, c])]) if bool(state.committed[r, c]) else None
                     for c in range(cols)] for r in range(rows)]
            trace.append({
                "round": rounds, "cells": cells, "grid": grid,
                "candidates": [{"row": frontier[i][0], "col": frontier[i][1],
                                "token": tokenizer.decode([tokens_h[i]]),
                                "entropy": round(entropy_h[i], 3), "committed": i in taken}
                               for i in order],
                "text": "\n".join("".join(x for x in row if x is not None) for row in grid),
            })
    return state, {"rounds": rounds, "cells": cells, "ended_rows": sum(ended), "decoder": dec}


def demo_decode(model, tokenizer, specials, *, policy: str, rows: int, cols: int, width: int,
                seed_tokens, temperature: float, top_p: float, seed: int, quantile: float = 0.6,
                cache: dict | None = None, trace: list | None = None, active_rows: int | None = None) -> dict:
    """One traced decode for the interactive demos (app.py, gradio_app.py):
    the deferral threshold is calibrated on a full-width warm-up decode of
    the same prompt (the `quantile` of the entropies actually seen), then
    the requested policy runs. Decoders are cached per grid shape in
    `cache`, so after the first call a round costs one graph replay. Pass
    `trace` (an empty list) to watch the rounds arrive while decoding runs
    in another thread."""

    import math
    import time

    device = model.device
    dtype = next(model.parameters()).dtype
    graph = device.type == "cuda"
    cache = {} if cache is None else cache

    def run(policy, width, threshold, seed, trace=None):
        state, stats = decode_free_fused(
            model, specials, rows=rows, cols=cols, width=width, policy=policy, threshold=threshold,
            seed_tokens=seed_tokens, temperature=temperature, top_p=top_p,
            generator=torch.Generator(device=device).manual_seed(seed), dtype=dtype, graph=graph,
            decoder=cache.get((rows, cols, active_rows)), trace=trace, tokenizer=tokenizer, active_rows=active_rows)
        cache[(rows, cols, active_rows)] = stats.pop("decoder")
        return stats

    threshold = math.inf
    if policy == "defer":
        warm: list = []
        run("lclm", active_rows or rows, math.inf, 0, warm)
        seen = sorted(c["entropy"] for step in warm for c in step["candidates"])
        threshold = seen[int(quantile * (len(seen) - 1))] if seen else math.inf
    trace = [] if trace is None else trace
    start = time.perf_counter()
    stats = run(policy, width, threshold, seed, trace)
    seconds = time.perf_counter() - start
    return {"policy": policy, "rounds": stats["rounds"], "cells": stats["cells"], "trace": trace,
            "threshold": None if threshold == math.inf else threshold,
            "seconds": round(seconds, 3), "ms_per_round": round(1000 * seconds / max(stats["rounds"], 1), 2)}


class StaticCausalDecoder:
    """The AR twin's one-token step with a static K/V cache and a CUDA graph."""

    def __init__(self, model, capacity: int, dtype=torch.float32, fused_rope=False, shared_rope=False):
        self.model, self.capacity, self.dtype = model, capacity, dtype
        self.fused_rope = fused_rope
        self.shared_rope = shared_rope
        self.device = next(model.parameters()).device
        block = model.blocks[0]
        self.heads = block.heads
        self.head_dim = model.embed.embedding_dim // self.heads
        dev = self.device
        self.K = [torch.zeros(1, self.heads, capacity, self.head_dim, dtype=dtype, device=dev)
                  for _ in model.blocks]
        self.V = [torch.zeros_like(k) for k in self.K]
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        half = self.head_dim // 2
        self.freqs = 10000.0 ** (-torch.arange(0, half, device=dev, dtype=torch.float32) / half)
        self.slot_index = torch.arange(capacity, device=dev)
        self.graph = None
        self.out = None

    @torch.no_grad()
    def prefill(self, prompt: torch.Tensor) -> torch.Tensor:
        """Run the prompt through the reference cached path, copy its K/V in;
        returns the last position's logits."""
        cache = self.model.empty_cache()
        with _autocast(self.model, self.dtype):
            logits = self.model.step(prompt, cache, offset=0)[:, -1].float()
        n0 = prompt.shape[1]
        for index, layer_cache in enumerate(cache):
            self.K[index][:, :, :n0] = layer_cache["k"].to(self.dtype)
            self.V[index][:, :, :n0] = layer_cache["v"].to(self.dtype)
        self.pos.fill_(n0)
        return logits

    def _rope_tables(self):
        angles = self.pos.float()[:, None] * self.freqs[None]                   # (1, half)
        cos, sin = angles.cos()[None, None], angles.sin()[None, None]           # (1, 1, 1, half)
        return cos, sin

    def _rope(self, t, tables=None):
        cos, sin = self._rope_tables() if tables is None else tables
        if self.fused_rope:
            from .fused_rope import fused_rotate
            return fused_rotate(t, cos, sin, interleaved=False)
        half = self.head_dim // 2
        left, right = t[..., :half], t[..., half:]
        return torch.cat([left * cos - right * sin, left * sin + right * cos], dim=-1)

    def _forward(self):
        model = self.model
        x = model.embed(self.tok)
        mask = (self.slot_index <= self.pos)[None, None, None]                  # (1, 1, 1, L)
        tables = self._rope_tables() if self.shared_rope else None
        for index, block in enumerate(model.blocks):
            q, k, v = block.qkv(block.norm1(x)).chunk(3, dim=-1)
            shape = (1, 1, self.heads, self.head_dim)
            q = self._rope(q.view(shape).transpose(1, 2), tables)
            k = self._rope(k.view(shape).transpose(1, 2), tables)
            v = v.view(shape).transpose(1, 2)
            self.K[index].index_copy_(2, self.pos, k.to(self.dtype))
            self.V[index].index_copy_(2, self.pos, v.to(self.dtype))
            attended = torch.nn.functional.scaled_dot_product_attention(
                q.to(self.dtype), self.K[index], self.V[index], attn_mask=mask)
            x = x + block.proj(attended.transpose(1, 2).reshape(1, 1, -1))
            x = x + block.down(torch.nn.functional.gelu(block.up(block.norm2(x))))
        self.pos.add_(1)
        return model.head(model.norm(x))[:, -1].float()

    def _run(self):
        with _autocast(self.model, self.dtype):
            return self._forward()

    @torch.no_grad()
    def capture(self):
        saved = self.pos.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._run()
        self.pos.copy_(saved)  # the warm-up steps wrote scratch at pos, pos+1; they are overwritten

    @torch.no_grad()
    def step(self, token: int) -> torch.Tensor:
        self.tok.fill_(token)
        if self.graph is not None:
            self.graph.replay()
            return self.out
        return self._run()


@torch.no_grad()
def ar_free_run_static(model, specials, seed_tokens, *, rows, max_tokens, generator,
                       dtype=torch.float32, graph=False, decoder=None):
    """The twin's free run on the static decoder: sample until `rows` <eol>
    or `max_tokens`; returns (generated tokens, decoder) -- pass the decoder
    back in to reuse its buffers and graph."""
    dec = decoder or StaticCausalDecoder(model, capacity=len(seed_tokens) + 2 + max_tokens + 2, dtype=dtype)
    prompt = torch.tensor([[specials.bos, specials.sot, *seed_tokens]], device=dec.device)
    logits = dec.prefill(prompt)
    if graph and dec.graph is None:
        dec.capture()
    out, eols = [], 0
    for _ in range(max_tokens):
        tok = int(_sample(logits, 1.0, 0.95, generator))
        out.append(tok)
        if tok == specials.eol:
            eols += 1
            if eols >= rows:
                break
        logits = dec.step(tok)
    return out, dec
