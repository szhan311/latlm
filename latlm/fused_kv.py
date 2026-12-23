"""Copy row-sorted K/V banks in one inference kernel."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_banks(K, V, ORDER, OUT_K, OUT_V, L: tl.constexpr, H: tl.constexpr,
                  D: tl.constexpr, KH: tl.constexpr, KL: tl.constexpr, KD: tl.constexpr,
                  VH: tl.constexpr, VL: tl.constexpr, VD: tl.constexpr,
                  BANKS: tl.constexpr, OUT_L: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < BANKS * L * H * D
    d = index % D
    h = index // D % H
    bank_row = index // (H * D)
    row = tl.load(ORDER + bank_row, valid, 0)
    key = tl.load(K + h * KH + row * KL + d * KD, valid, 0)
    value = tl.load(V + h * VH + row * VL + d * VD, valid, 0)
    out_index = ((bank_row // L * OUT_L + bank_row % L) * H + h) * D + d
    tl.store(OUT_K + out_index, key, valid)
    tl.store(OUT_V + out_index, value, valid)


def gather_kv_banks(k, v, order, *, capacity=None):
    """Match indexed K/V in the copied prefix of each bank.

    Optional extra capacity preserves an attention kernel's original launch
    geometry. That tail is not initialized and must remain outside every
    query's cache-sequence bounds.
    """
    if k.device.type != "cuda" or k.shape != v.shape or k.shape[0] != 1:
        raise ValueError("expect one CUDA K/V cache")
    _, heads, length, dim = k.shape
    if order.ndim != 2 or order.shape[1] != length or not order.is_contiguous():
        raise ValueError("expect contiguous row-index banks")
    banks = order.shape[0]
    capacity = length if capacity is None else capacity
    if capacity < length:
        raise ValueError("bank capacity cannot truncate source rows")
    shape = (banks, capacity, heads, dim)
    keys, values = [torch.empty(shape, device=k.device, dtype=k.dtype) for _ in range(2)]
    _gather_banks[(triton.cdiv(banks * length * heads * dim, 256),)](
        k, v, order, keys, values, length, heads, dim, *k.stride()[1:], *v.stride()[1:],
        banks, capacity, 256, num_warps=4)
    return keys, values
