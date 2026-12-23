"""Static-cache native LCLM with the existing waterfall and corrected anchors.

Only cache execution changes. The scheduling/termination loop is shared with
the reference decoder. Each request computes fresh prompt states. Explicit
rotary positions are independent of append positions in the causal cache.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .lclm_finetune import Cache, generate


class _Chunk:
    def __init__(self, cache, width):
        self.cache, self.width = cache, width
        self.tokens = torch.zeros(1, width, dtype=torch.long, device=cache.device)
        self.positions = torch.zeros(width, dtype=torch.long, device=cache.device)
        self.offset = torch.zeros(1, dtype=torch.long, device=cache.device)
        self.indices = torch.arange(width, device=cache.device)
        self.graph = self.output = None

    def rotary_tables(self):
        angles = self.positions.float()[:, None] * self.cache.freqs[None]
        cos, sin = angles.cos()[None, None], angles.sin()[None, None]
        return cos, sin

    def rotate(self, tensor, tables=None):
        cos, sin = self.rotary_tables() if tables is None else tables
        if self.cache.fused_rope:
            from .fused_rope import fused_rotate
            return fused_rotate(tensor, cos, sin, interleaved=False)
        half = self.cache.head_dim // 2
        left, right = tensor[..., :half], tensor[..., half:]
        return torch.cat([left * cos - right * sin, left * sin + right * cos], dim=-1)

    def run(self):
        cache = self.cache
        slots = self.indices + self.offset
        mask = (cache.slot_index[None, :] <= slots[:, None])[None, None]
        x = cache.model.embed(self.tokens)
        shape = (1, self.width, cache.heads, cache.head_dim)
        tables = self.rotary_tables() if cache.shared_rope else None
        for index, block in enumerate(cache.model.blocks):
            q, k, v = block.qkv(block.norm1(x)).chunk(3, dim=-1)
            q = self.rotate(q.view(shape).transpose(1, 2), tables)
            k = self.rotate(k.view(shape).transpose(1, 2), tables)
            v = v.view(shape).transpose(1, 2)
            cache.K[index].index_copy_(2, slots, k)
            cache.V[index].index_copy_(2, slots, v)
            attended = F.scaled_dot_product_attention(q, cache.K[index], cache.V[index], attn_mask=mask)
            x = x + block.proj(attended.transpose(1, 2).reshape(1, self.width, -1))
            x = x + block.down(F.gelu(block.up(block.norm2(x))))
        return cache.model.head(cache.model.norm(x))[0].float()

    @torch.no_grad()
    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.run()


class StaticLCLMCache:
    """Variable-width causal chunks sharing one static K/V allocation."""
    def __init__(self, model, capacity, max_width, *, graph=True, fused_rope=True, shared_rope=False):
        self.model, self.capacity, self.max_width = model, capacity, max_width
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        if self.dtype != torch.float32:
            raise ValueError("this verified native-LCLM runner uses FP32")
        self.fused_rope = fused_rope
        self.shared_rope = shared_rope
        self.heads = model.blocks[0].heads
        self.head_dim = model.embed.embedding_dim // self.heads
        self.K = [torch.zeros(1, self.heads, capacity, self.head_dim, device=self.device, dtype=self.dtype)
                  for _ in model.blocks]
        self.V = [torch.zeros_like(k) for k in self.K]
        self.slot_index = torch.arange(capacity, device=self.device)
        half = self.head_dim // 2
        self.freqs = 10000.0 ** (-torch.arange(half, device=self.device, dtype=torch.float32) / half)
        self.chunks = {n: _Chunk(self, n) for n in range(1, max_width + 1)}
        if graph:
            for chunk in self.chunks.values():
                chunk.capture()
        self.reset()

    def reset(self):
        self.length = 0
        self.needs_prefill = True
        self.history = []

    @torch.no_grad()
    def forward(self, tokens, positions):
        n = len(tokens)
        if n != len(positions) or n < 1 or self.length + n > self.capacity:
            raise ValueError("invalid token/position lengths or cache overflow")
        self.history.append((tuple(tokens), tuple(positions)))
        if self.needs_prefill:
            prefix = Cache(self.model, self.device)
            logits = prefix.forward(tokens, positions)
            for k, v, pk, pv in zip(self.K, self.V, prefix.k, prefix.v):
                k[:, :, :n].copy_(pk)
                v[:, :, :n].copy_(pv)
            self.length = n
            self.needs_prefill = False
            return logits
        if n not in self.chunks:
            raise ValueError("unprepared native-LCLM chunk width")
        chunk = self.chunks[n]
        chunk.tokens.copy_(torch.tensor([tokens], device=self.device))
        chunk.positions.copy_(torch.tensor(positions, device=self.device))
        chunk.offset.fill_(self.length)
        if chunk.graph is None:
            logits = chunk.run()
        else:
            chunk.graph.replay()
            logits = chunk.output
        self.length += n
        return logits


class TaskLCLMDecoder:
    def __init__(self, model, specials, *, graph=True, fused_rope=True, shared_rope=False):
        self.model, self.specials = model, specials
        self.graph, self.fused_rope = graph, fused_rope
        self.shared_rope = shared_rope
        self.handles = {}

    def prepare(self, capacity, max_width):
        key = (capacity, max_width)
        if key not in self.handles:
            self.handles[key] = StaticLCLMCache(self.model, capacity, max_width,
                                               graph=self.graph, fused_rope=self.fused_rope,
                                               shared_rope=self.shared_rope)
        return self.handles[key]

    @torch.no_grad()
    def decode(self, prompt_lines, k_lines, max_len, *, capacity):
        cache = self.handles[capacity, k_lines + 1]
        cache.reset()
        return generate(self.model, prompt_lines, k_lines, self.specials,
                        cache.device, max_len, cache=cache)
