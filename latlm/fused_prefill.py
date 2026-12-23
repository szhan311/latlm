"""Compute the original lattice prefix K/V with less redundant execution.

The input is the unchanged compact batch, including its exact visibility
mask. Rotary tables are shared by layers; FP32 uses one projection for both
query and token-biased K/V residuals. BF16 preserves the original projection
shapes and BF16 rotary rounding. Final-layer attention and FFN
are unnecessary because callers consume only the prefix keys and values.
No input-dependent activations survive between requests.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .graph_decode import _rope_tables, _rotate
from .model import LatLMCache


@torch.no_grad()
def fused_prefix_cache(model, batch):
    dtype = next(model.parameters()).dtype
    if model.training or dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("fused prefix cache requires an evaluation-mode FP32 or BF16 model")
    if batch.coords.shape[0] != 1:
        raise ValueError("fused prefix cache expects one request")
    first = model.layers[0].attention
    heads, dim = first.n_heads, first.head_dim
    n = batch.coords.shape[1]
    if n == 0:
        return model.empty_cache()
    rotate = _rotate
    if model.device.type == 'cuda' and dtype == torch.float32:
        from .fused_rope import fused_rotate
        rotate = fused_rotate
    cos, sin = _rope_tables(batch.coords[0], dim, first.rope_base,
                           dtype, model.device)
    x = model._cells(batch.features)
    bias = model.token_embedding(batch.kv_tokens)
    keys, values = [], []
    mask = batch.attention_mask[:, None]
    for index, layer in enumerate(model.layers):
        attention = layer.attention
        if (attention.n_heads, attention.head_dim, attention.rope_base) != (
                heads, dim, first.rope_base):
            raise ValueError("prefix layers must share rotary geometry")
        h = layer.attention_norm(x)
        d = heads * dim
        if dtype == torch.float32:
            projected = attention.qkv(torch.cat((h, h + bias), dim=1))
            q_values = projected[:, :n, :d]
            kv = projected[:, n:]
        else:
            # Preserve the original BF16 GEMM shapes and intermediate rotary
            # rounding. The FP32 fused-rotary kernel is not interchangeable
            # with the prefix model's BF16 tables and BF16 products.
            q_values = attention.qkv(h)[..., :d] if index + 1 < len(model.layers) else None
            kv = attention.qkv(h + bias)
        k = kv[..., d:2*d].view(1, n, heads, dim).transpose(1, 2)
        v = kv[..., 2*d:].view(1, n, heads, dim).transpose(1, 2)
        k = rotate(k, cos, sin)
        keys.append(k)
        values.append(v)
        if index + 1 == len(model.layers):
            break
        q = q_values.view(1, n, heads, dim).transpose(1, 2)
        q = rotate(q, cos, sin)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + attention.out(attended.transpose(1, 2).reshape(1, n, d))
        x = x + layer.ffn(layer.ffn_norm(x))
    return LatLMCache(tuple(keys), tuple(values), int(batch.valid.sum()),
                     batch.coords[0, :, 0])
