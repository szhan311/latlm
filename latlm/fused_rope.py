"""One inference kernel for the existing rotary multiply/add sequence.

The float32 tables, operation order and intermediate rounding are retained.
FP fusion is disabled so the kernel does not replace multiply/add with FMA.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_kernel(T, C, S, O, N: tl.constexpr, H: tl.constexpr, HALF: tl.constexpr,
                   TS0: tl.constexpr, TS1: tl.constexpr, TS2: tl.constexpr, TS3: tl.constexpr,
                   CS2: tl.constexpr, CS3: tl.constexpr, SS2: tl.constexpr, SS3: tl.constexpr,
                   INTERLEAVED: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = index % HALF
    n = index // HALF % N
    h = index // (HALF * N) % H
    b = index // (HALF * N * H)
    valid = index < N * H * HALF
    base = b * TS0 + h * TS1 + n * TS2
    if INTERLEAVED:
        left, right = 2 * d, 2 * d + 1
    else:
        left, right = d, d + HALF
    even = tl.load(T + base + left * TS3, valid, 0).to(tl.float32)
    odd = tl.load(T + base + right * TS3, valid, 0).to(tl.float32)
    cos = tl.load(C + n * CS2 + d * CS3, valid, 0)
    sin = tl.load(S + n * SS2 + d * SS3, valid, 0)
    first = even * cos - odd * sin
    second = even * sin + odd * cos
    out_base = (h * N + n) * (2 * HALF)
    tl.store(O + out_base + left, first, valid)
    tl.store(O + out_base + right, second, valid)


def fused_rotate(t, cos, sin, *, interleaved=True):
    """Match the task graph's interleaved 2D or AR's split-half rotation."""
    if t.device.type != "cuda" or t.ndim != 4 or t.shape[0] != 1:
        raise ValueError("fused rotation expects a single CUDA request")
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError("preserve float32 rotary tables")
    _, heads, n, dim = t.shape
    if dim % 2 or cos.shape != sin.shape or cos.shape not in ((1, 1, n, dim // 2), (1, 1, 1, dim // 2)):
        raise ValueError("incompatible rotary shape")
    out = torch.empty(t.shape, dtype=torch.float32, device=t.device)
    cstride = cos.stride(2) if cos.shape[2] > 1 else 0
    sstride = sin.stride(2) if sin.shape[2] > 1 else 0
    _rotate_kernel[(triton.cdiv(heads * n * (dim // 2), 256),)](
        t, cos, sin, out, n, heads, dim // 2, *t.stride(),
        cstride, cos.stride(3), sstride, sin.stride(3), interleaved, 256,
        num_warps=4, enable_fp_fusion=False)
    return out
