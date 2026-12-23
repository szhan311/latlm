"""The lattice decoder: one transformer over the compact layout.

Every committed cell is one sequence position with 2-D rotary coordinates
(row, column). Its own token reaches attention only through keys and
values, so the position's residual stream can be scored for that token;
a cell attends to cells committed in strictly earlier rounds. Decoding
keeps an append-only K/V cache and scores frontier cells as fresh queries
against it (`score_frontier`), or -- for speed -- through
`graph_decode.StaticLatticeDecoder`, which computes the same numbers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from itertools import groupby
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import LatLMBatch, compact_features
from .lattice import Coordinate, ProductLatticeState


_USE_FLEX = os.environ.get("LATLM_FLEX_ATTENTION", "1") != "0"
_flex_attention = None
_create_block_mask = None
if _USE_FLEX:
    try:
        from torch.nn.attention.flex_attention import (
            create_block_mask as _create_block_mask,
            flex_attention as _flex_attention,
        )

        _flex_attention = torch.compile(_flex_attention, dynamic=False)
        # Compact batches are padded to the longest trajectory in the batch,
        # so the sequence length takes a few dozen distinct values over a run.
        # dynamic=False recompiles per shape; the default limit (8) would
        # silently fall back to eager flex, which is slower than the dense
        # mask it replaces.
        torch._dynamo.config.cache_size_limit = max(
            torch._dynamo.config.cache_size_limit, 512
        )
    except Exception:  # pragma: no cover - older torch
        _USE_FLEX = False


def build_lattice_block_mask(batch: LatLMBatch):
    """The lattice's attention rule as a predicate the fused kernel evaluates:
    identical to ``data._make_compact_mask`` plus the optional row window.
    Measured, not assumed: the kernel alone is 5x faster than the dense mask
    but the full 482M step is 0.94x at batch 64, so the training scripts keep
    LATLM_FLEX_ATTENTION=0 and this stays a tested, numerically identical
    alternative (tests/test_flex_compact.py)."""

    # The fused kernel exists for CUDA; on CPU the compiled path fails on
    # small shapes and buys nothing, so fall back to the explicit mask.
    if _create_block_mask is None or not batch.commit_rounds.is_cuda:
        return None
    rounds, valid, is_query = batch.commit_rounds, batch.valid, batch.is_query
    rows = batch.coords[..., 0]
    window = batch.row_window
    batch_size, length = rounds.shape

    def mask_mod(b, h, q_idx, kv_idx):
        earlier = rounds[b, q_idx] > rounds[b, kv_idx]
        allowed = earlier & valid[b, q_idx] & valid[b, kv_idx]
        if window is not None:
            distance = rows[b, q_idx] - rows[b, kv_idx]
            allowed = allowed & (distance >= 0) & (distance < window)
        return allowed | ((q_idx == kv_idx) & ~is_query[b, q_idx])

    return _create_block_mask(mask_mod, batch_size, None, length, length, device=rounds.device)


@dataclass(frozen=True)
class LatLMConfig:
    vocab_size: int
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    dropout: float = 0.0
    rope_base: float = 10_000.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size <= 1:
            raise ValueError("vocab_size must be greater than one")
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads:
            raise ValueError("d_model must be a positive multiple of n_heads")
        if (self.d_model // self.n_heads) % 4:
            raise ValueError("each attention head must be divisible by 4 for 2D RoPE")
        if self.n_layers <= 0 or self.d_ff <= 0:
            raise ValueError("layer and hidden dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0 or self.rope_base <= 0:
            raise ValueError("dropout must be in [0, 1) and rope_base must be positive")

    @classmethod
    def from_dict(cls, values: dict) -> LatLMConfig:
        """Accepts stored configs, including the retired keys (coupling_dim,
        mtp_depth) that checkpoints written before 2026-09-03 carry."""

        if values.get("mtp_depth"):
            raise ValueError("MTP checkpoints are no longer supported")
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})


# Parameters of heads that no longer exist (readiness/risk/regret decision
# head, pairwise coupling head, MTP blocks); checkpoints written before
# 2026-09-03 carry them, untrained.
LEGACY_PREFIXES = ("decision_head.", "coupling_projection.", "coupling_head.", "mtp_")


def strip_legacy_state(state_dict: dict) -> dict:
    return {k: v for k, v in state_dict.items() if not k.startswith(LEGACY_PREFIXES)}


@dataclass(frozen=True)
class LatLMCache:
    keys: tuple[torch.Tensor | None, ...]
    values: tuple[torch.Tensor | None, ...]
    num_tokens: int
    # Row of each cached cell, so attention can be limited to a band of rows.
    key_rows: torch.Tensor | None = None


@dataclass(frozen=True)
class FrontierScores:
    coords: tuple[Coordinate, ...]
    logits: torch.Tensor


class LatLMAttention(nn.Module):
    def __init__(self, config: LatLMConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.rope_base = config.rope_base
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)

    def project(self, x, coords, kv_bias=None):
        batch_size, length, _ = x.shape
        if kv_bias is None:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
        else:
            # Queries read the residual stream, which never holds the cell's own
            # token; keys and values additionally carry it, so later rounds can
            # see it and the cell's own prediction cannot.
            q = self.qkv(x).chunk(3, dim=-1)[0]
            _, k, v = self.qkv(x + kv_bias).chunk(3, dim=-1)

        def split_heads(tensor):
            return tensor.view(batch_size, length, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))
        return _apply_2d_rope(q, coords, self.rope_base), _apply_2d_rope(k, coords, self.rope_base), v

    def finish(self, attended):
        batch_size, _, length, _ = attended.shape
        return self.out(attended.transpose(1, 2).reshape(batch_size, length, -1))

    def forward_full(self, x, coords, attention_mask, block_mask=None, kv_bias=None):
        q, k, v = self.project(x, coords, kv_bias)
        if block_mask is not None:
            attended = _flex_attention(q, k, v, block_mask=block_mask)
        else:
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask[:, None, :, :],
                dropout_p=self.dropout if self.training else 0.0,
            )
        return self.finish(attended)

    def forward_incremental(self, x, coords, cached_k, cached_v, kv_bias=None,
                            allow_self: bool = True, band=None):
        q, new_k, new_v = self.project(x, coords, kv_bias)
        previous = 0 if cached_k is None else cached_k.shape[2]
        k = new_k if cached_k is None else torch.cat((cached_k, new_k), dim=2)
        v = new_v if cached_v is None else torch.cat((cached_v, new_v), dim=2)
        batch_size, _, group_size, _ = q.shape
        allowed = torch.zeros((batch_size, group_size, previous + group_size),
                              dtype=torch.bool, device=x.device)
        allowed[:, :, :previous] = True if band is None else band
        if allow_self:
            diagonal = torch.arange(group_size, device=x.device)
            allowed[:, diagonal, previous + diagonal] = True
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed[:, None, :, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.finish(attended), new_k, new_v


class LatLMBlock(nn.Module):
    def __init__(self, config: LatLMConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = LatLMAttention(config)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff, bias=False),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model, bias=False),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward_full(self, x, coords, attention_mask, block_mask=None, kv_bias=None):
        x = x + self.dropout(self.attention.forward_full(
            self.attention_norm(x), coords, attention_mask, block_mask, kv_bias))
        return x + self.dropout(self.ffn(self.ffn_norm(x)))

    def forward_incremental(self, x, coords, cached_k, cached_v, kv_bias=None,
                            allow_self: bool = True, band=None):
        attended, new_k, new_v = self.attention.forward_incremental(
            self.attention_norm(x), coords, cached_k, cached_v, kv_bias, allow_self, band)
        x = x + self.dropout(attended)
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x, new_k, new_v


class FrontierCoupledTransformer(nn.Module):
    """The lattice decoder (the class keeps the project's original name)."""

    feature_dim = 8
    # Divisors for the column and row features; must match the values the
    # checkpoint was trained with (see data.compact_features). column_scale
    # None = the legacy leaky divisor; row_scale None = grid height, 0 = no
    # absolute row feature (rolling rows).
    column_scale = None
    row_scale = None
    # Rows a cell may look back over. None keeps full attention; setting it to
    # the training grid's height lets a document of any length be decoded,
    # because the row axis is rotary and only distances matter.
    row_window = None
    # The void token id, or None: when set, void cells are committed to the
    # lattice state but never appended to the cache (see data.build_compact_batch).
    void_token_id: int | None = None

    def __init__(self, config: LatLMConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        self.query_embedding = nn.Parameter(torch.empty(config.d_model))
        nn.init.normal_(self.query_embedding, std=0.02)
        self.feature_projection = nn.Linear(self.feature_dim, config.d_model, bias=False)
        self.input_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(LatLMBlock(config) for _ in range(config.n_layers))
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, specials=None, device="cpu", *,
                        row_window: int | None = None) -> FrontierCoupledTransformer:
        """A stage1 / fine-tune checkpoint as a scoring model: legacy head
        weights dropped, feature divisor, row window and void handling set
        from the stored experiment config. `row_window` overrides the stored
        value (fine-tunes store one; pretraining checkpoints do not)."""

        settings = checkpoint.get("experiment_config", {})
        model = cls(LatLMConfig.from_dict(checkpoint["model_config"])).to(device)
        model.load_state_dict(strip_legacy_state(checkpoint["model"]))
        model.column_scale = settings.get("column_scale")
        model.row_scale = settings.get("row_scale")
        # Historical task fine-tunes used per-grid coordinates in collate,
        # despite copying the pretraining scales into their metadata. Resolve
        # that convention here so every evaluation and continuation agrees.
        if ("task_args" in settings or "context_rows" in settings) and "coordinate_version" not in settings:
            model.column_scale = model.row_scale = None
        model.row_window = settings.get("row_window") if row_window is None else row_window
        if settings.get("drop_void"):
            if specials is None:
                raise ValueError("checkpoint was trained with drop_void; pass specials")
            model.void_token_id = specials.void
        return model.eval()

    @property
    def device(self) -> torch.device:
        return self.query_embedding.device

    def _cells(self, features: torch.Tensor) -> torch.Tensor:
        """Residual-stream input of a cell: the query marker plus its position."""
        features = features.to(self.feature_projection.weight.dtype)  # features are built in fp32; weights may be bf16
        return self.input_dropout(self.query_embedding.view(1, 1, -1) + self.feature_projection(features))

    def forward(self, batch: LatLMBatch, *, return_logits: bool = True) -> torch.Tensor | None:
        """Logits at every position of a compact batch."""
        x = self._cells(batch.features)
        kv_bias = self.token_embedding(batch.kv_tokens)
        block_mask = build_lattice_block_mask(batch) if _USE_FLEX else None
        for layer in self.layers:
            x = layer.forward_full(x, batch.coords, batch.attention_mask, block_mask, kv_bias)
        return self.lm_head(self.final_norm(x)) if return_logits else None

    def empty_cache(self) -> LatLMCache:
        return LatLMCache(
            keys=tuple(None for _ in self.layers), values=tuple(None for _ in self.layers),
            num_tokens=0, key_rows=torch.zeros(0, dtype=torch.long, device=self.device),
        )

    def build_cache(self, state: ProductLatticeState) -> LatLMCache:
        cache = self.empty_cache()
        for _, round_entries in groupby(state.committed_entries(), key=lambda item: item[2]):
            group = list(round_entries)
            cache = self.append_committed(cache, state, [c for c, _, _ in group], [t for _, t, _ in group])
        return cache

    def append_committed(self, cache: LatLMCache, state: ProductLatticeState,
                         coords: Sequence[Coordinate], token_ids) -> LatLMCache:
        if not coords:
            raise ValueError("cannot append an empty commit group")
        if self.void_token_id is not None:
            tokens = [int(t) for t in token_ids]
            keep = [i for i, t in enumerate(tokens) if t != self.void_token_id]
            if not keep:
                return cache
            if len(keep) != len(coords):
                coords = [coords[i] for i in keep]
                token_ids = [tokens[i] for i in keep]
        token_tensor = torch.as_tensor(token_ids, dtype=torch.long, device=self.device)
        if token_tensor.shape != (len(coords),):
            raise ValueError("token_ids must align with coords")
        if (token_tensor < 0).any() or (token_tensor >= self.config.vocab_size).any():
            raise ValueError("a committed token ID is outside the model vocabulary")
        coord_tensor = torch.tensor(coords, dtype=torch.long, device=self.device)[None]
        features = compact_features(state.rows, state.cols, coords, self.column_scale, self.row_scale).to(self.device)[None]
        x = self._cells(features)
        kv_bias = self.token_embedding(token_tensor[None])
        new_rows = coord_tensor[0, :, 0]
        band = self._row_band(cache, new_rows)
        keys, values = [], []
        for index, layer in enumerate(self.layers):
            # A cell never sees its own key, except in the very first group,
            # whose attention rows would otherwise be empty.
            x, new_k, new_v = layer.forward_incremental(
                x, coord_tensor, cache.keys[index], cache.values[index], kv_bias,
                allow_self=cache.keys[index] is None, band=band)
            keys.append(new_k if cache.keys[index] is None else torch.cat((cache.keys[index], new_k), dim=2))
            values.append(new_v if cache.values[index] is None else torch.cat((cache.values[index], new_v), dim=2))
        key_rows = (new_rows if cache.key_rows is None or cache.key_rows.numel() == 0
                    else torch.cat((cache.key_rows, new_rows)))
        return LatLMCache(tuple(keys), tuple(values), cache.num_tokens + len(coords), key_rows)

    def _row_band(self, cache: LatLMCache, query_rows: torch.Tensor):
        """Which cached cells each query may see, given the row window."""
        if self.row_window is None or cache.key_rows is None or cache.num_tokens == 0:
            return None
        distance = query_rows[:, None] - cache.key_rows[None, :]
        return ((distance >= 0) & (distance < self.row_window))[None]

    def score_frontier(self, state: ProductLatticeState, cache: LatLMCache | None = None,
                       coords: Sequence[Coordinate] | None = None) -> FrontierScores:
        cache = self.build_cache(state) if cache is None else cache
        expected = int(
            (state.committed & (state.token_ids != self.void_token_id)).sum().item()
            if self.void_token_id is not None else state.committed.sum().item())
        if cache.num_tokens != expected:
            raise ValueError(f"cache has {cache.num_tokens} tokens but state has {expected}")
        frontier = state.frontier()
        coords = frontier if coords is None else list(coords)
        if not coords or not set(coords).issubset(frontier):
            raise ValueError("candidate queries must be a non-empty subset of the legal frontier")
        coord_tensor = torch.tensor(coords, dtype=torch.long, device=self.device)[None]
        features = compact_features(state.rows, state.cols, coords, self.column_scale, self.row_scale).to(self.device)[None]
        x = self._cells(features)
        band = self._row_band(cache, coord_tensor[0, :, 0])
        for index, layer in enumerate(self.layers):
            x, _, _ = layer.forward_incremental(
                x, coord_tensor, cache.keys[index], cache.values[index], allow_self=False, band=band)
        return FrontierScores(tuple(coords), self.lm_head(self.final_norm(x))[0])


def _apply_2d_rope(tensor, coords, base):
    axis_size = tensor.shape[-1] // 2
    row = _apply_axis_rope(tensor[..., :axis_size], coords[..., 0], base)
    col = _apply_axis_rope(tensor[..., axis_size:], coords[..., 1], base)
    return torch.cat((row, col), dim=-1)


def _apply_axis_rope(tensor, positions, base):
    axis_size = tensor.shape[-1]
    inv_frequency = 1.0 / (base ** (
        torch.arange(0, axis_size, 2, device=tensor.device, dtype=torch.float32) / axis_size))
    angles = positions.float()[:, None, :, None] * inv_frequency[None, None, None, :]
    cos, sin = angles.cos().to(tensor.dtype), angles.sin().to(tensor.dtype)
    even, odd = tensor[..., 0::2], tensor[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
