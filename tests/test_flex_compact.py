"""The compact layout's FlexAttention predicate must match its dense mask.

Until 2026-08-30 the fused kernel was wired only for the trajectory layout
(``model.forward`` gated it with ``and not compact``), so every compact-layout
run -- all of the 482M ones -- paid the dense-mask attention path, 5x slower
at that shape. These tests pin that the block-mask predicate reproduces
``_make_compact_mask`` exactly, with and without a row window, and that the
model's output is the same either way. CUDA only: the predicate is not built
on CPU.
"""

from __future__ import annotations

import os

import pytest
import torch

from latlm.data import build_compact_batch, sample_packed_lattice
from latlm.lattice import pack_token_lines
from latlm.model import LatLMConfig, FrontierCoupledTransformer, build_lattice_block_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

SPECIALS = dict(bos_token_id=60, sot_token_id=61, eol_token_id=62, void_token_id=63)


def _batch(row_window=None, seed=0):
    gen = torch.Generator().manual_seed(seed)
    lines = [
        [(1, 2, 3, 4), (5, 6), (7, 8, 9), (10,), (11, 12, 13), (14, 15)],
        [(20, 21), (22, 23, 24, 25, 26), (27,), (28, 29), (30, 31, 32), (33,)],
        [(40,), (41, 42), (43, 44, 45, 46), (47, 48), (49,), (50, 51, 52)],
    ]
    examples = []
    for ls in lines:
        packed = pack_token_lines(ls, **SPECIALS)
        n = int(torch.randint(1, packed.targets.numel(), (), generator=gen))
        examples.append(sample_packed_lattice(packed, num_committed=n, schedule="mixed",
                                              generator=gen))
    return build_compact_batch(examples, row_window=row_window, column_scale=66).to("cuda")


@pytest.mark.parametrize("row_window", [None, 2])
def test_block_mask_predicate_equals_dense_compact_mask(row_window):
    batch = _batch(row_window)
    block = build_lattice_block_mask(batch)
    assert block is not None, "flex path not taken (LATLM_FLEX_ATTENTION=0 or no CUDA)"
    b, _, length = batch.attention_mask.shape
    q = torch.arange(length, device="cuda")
    # Evaluate the predicate densely, exactly as the kernel would per element.
    dense_from_predicate = torch.stack([
        torch.stack([block.mask_mod(torch.tensor(i, device="cuda"), torch.tensor(0, device="cuda"),
                                    torch.full((length,), qi, device="cuda"), q)
                     for qi in range(length)])
        for i in range(b)
    ])
    assert torch.equal(dense_from_predicate, batch.attention_mask), (
        f"predicate differs from _make_compact_mask at "
        f"{int((dense_from_predicate ^ batch.attention_mask).sum())} entries"
    )


@pytest.mark.parametrize("row_window", [None, 2])
def test_compact_forward_is_the_same_with_and_without_flex(row_window, monkeypatch):
    import latlm.model as m

    if not m._USE_FLEX:
        pytest.skip("LATLM_FLEX_ATTENTION=0")
    torch.manual_seed(0)
    model = FrontierCoupledTransformer(
        LatLMConfig(vocab_size=64, d_model=64, n_heads=4, n_layers=2, d_ff=128)
    ).cuda().eval()
    model.column_scale = 66
    batch = _batch(row_window, seed=1)
    with torch.no_grad():
        flex = model(batch).clone()
        monkeypatch.setattr(m, "_USE_FLEX", False)
        dense = model(batch).clone()
    scored = batch.is_query & batch.valid
    diff = (flex - dense)[scored].abs().max().item()
    assert diff < 1e-4, f"flex and dense compact attention disagree: max |diff| = {diff:.3g}"
