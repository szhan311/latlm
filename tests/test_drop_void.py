"""Void cells can be left out of the model entirely.

A row that ends early is padded with <void> so the rows below can advance
(the order-ideal rule needs (r-1, c) committed before (r, c)). Those cells
carry nothing the <eol> did not already say, yet the compact layout gave
each one a position, a key/value and a query -- 41% of the valid positions
on the sentence corpus. `drop_void` keeps them in the lattice state and out
of the model: no position in the batch, no append to the cache.
"""

from __future__ import annotations

import torch

from latlm.data import build_compact_batch, sample_packed_lattice
from latlm.lattice import ProductLatticeState, pack_token_lines
from latlm.model import LatLMConfig, FrontierCoupledTransformer

SPECIALS = dict(bos_token_id=60, sot_token_id=61, eol_token_id=62, void_token_id=63)
VOID = SPECIALS["void_token_id"]


def _packed():
    # rows of very different lengths -> plenty of void cells
    return pack_token_lines([(1, 2, 3, 4, 5, 6), (7,), (8, 9), (10, 11, 12), (13,), (14, 15, 16, 17)],
                            **SPECIALS)


def _model():
    torch.manual_seed(0)
    m = FrontierCoupledTransformer(LatLMConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2, d_ff=64))
    m.column_scale = 66
    return m.eval()


def test_drop_void_removes_only_void_positions():
    packed = _packed()
    example = sample_packed_lattice(packed, num_committed=40, schedule="diagonal")
    full = build_compact_batch([example], column_scale=66)
    lean = build_compact_batch([example], column_scale=66, drop_void=VOID)
    assert (full.kv_tokens[full.valid] == VOID).sum() > 0, "fixture has no void cells"
    assert (lean.kv_tokens[lean.valid] == VOID).sum() == 0
    kept = full.valid & (full.kv_tokens != VOID)
    assert int(lean.valid.sum()) == int(kept.sum())
    # every supervised content cell survives, with the same target
    full_content = sorted(zip(map(tuple, full.coords[0][full.is_query[0] & full.content_targets[0]].tolist()),
                              full.targets[0][full.is_query[0] & full.content_targets[0]].tolist()))
    lean_content = sorted(zip(map(tuple, lean.coords[0][lean.is_query[0] & lean.content_targets[0]].tolist()),
                              lean.targets[0][lean.is_query[0] & lean.content_targets[0]].tolist()))
    assert full_content == lean_content


def test_void_stays_committed_in_the_state_so_legality_is_unchanged():
    packed = _packed()
    rows, cols = packed.targets.shape
    state = ProductLatticeState.empty(rows, cols)
    # commit row 0 fully (content + eol + voids) and row 1's anchor
    state.commit([(0, 0)], [int(packed.targets[0, 0])])
    for c in range(1, cols):
        state.commit([(0, c)], [int(packed.targets[0, c])])
    state.commit([(1, 0)], [int(packed.targets[1, 0])])
    assert (1, 1) in state.frontier()  # legal because (0, 1) is committed, void or not
    lean = build_compact_batch([__import__("latlm.data", fromlist=["TrainingExample"]).TrainingExample(
        state=state, targets=packed.targets, content_mask=packed.content_mask)], column_scale=66, drop_void=VOID)
    assert (lean.kv_tokens[lean.valid] == VOID).sum() == 0


@torch.no_grad()
def test_cache_skips_voids_and_scores_the_same_as_the_batched_forward():
    model = _model()
    model.void_token_id = VOID
    packed = _packed()
    rows, cols = packed.targets.shape
    state = ProductLatticeState.empty(rows, cols)
    state.commit([(0, 0)], [int(packed.targets[0, 0])])
    for c in range(1, cols):  # row 0: content, eol, then voids
        state.commit([(0, c)], [int(packed.targets[0, c])])
    for r in range(1, rows):
        state.commit([(r, 0)], [int(packed.targets[r, 0])])
    cache = model.build_cache(state)
    non_void = sum(1 for _, tok, _ in state.committed_entries() if tok != VOID)
    assert cache.num_tokens == non_void, (cache.num_tokens, non_void)
    # appending a group made only of voids is a no-op
    same = model.append_committed(cache, state, [(0, cols - 1)], [VOID])
    assert same.num_tokens == cache.num_tokens
    # incremental scoring of the frontier agrees with the batched forward on the
    # void-free compact batch (the cache path and the batch path must match)
    scores = model.score_frontier(state, cache=cache)
    frontier = list(scores.coords)
    probe = state.clone()
    probe.commit(frontier, [int(packed.targets[r, c]) for r, c in frontier])
    from latlm.data import TrainingExample
    batch = build_compact_batch([TrainingExample(state=probe, targets=packed.targets,
                                                 content_mask=packed.content_mask)],
                                column_scale=66, drop_void=VOID)
    logits = model(batch)[0]
    for i, coord in enumerate(frontier):
        pos = [j for j in range(batch.coords.shape[1]) if tuple(batch.coords[0, j].tolist()) == coord]
        assert len(pos) == 1
        torch.testing.assert_close(scores.logits[i], logits[pos[0]], atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_score_frontier_after_a_void_tail_is_committed():
    """score_frontier's own cache/state consistency check must be void-aware.

    Found 2026-09-01: it compared cache.num_tokens (which skips void, by
    design) against state.committed.sum() (which counts everything,
    including void) and raised spuriously any time a void cell had been
    committed -- crashing task_decode.decode / gsm8k reasoning_accuracy the
    moment a row shorter than the grid closed out. The fixture in the test
    above commits row 0, which happens to be the *longest* row in `_packed()`
    and so never reaches a void cell -- it passed without ever exercising
    this path. Row 1 (a single content token) does.
    """

    model = _model()
    model.void_token_id = VOID
    packed = _packed()
    rows, cols = packed.targets.shape
    state = ProductLatticeState.empty(rows, cols)
    for c in range(cols):  # row 0 is the fixture's longest row: no void here
        state.commit([(0, c)], [int(packed.targets[0, c])])
    for c in range(cols):  # row 1: one content token, <eol>, then void to the edge
        state.commit([(1, c)], [int(packed.targets[1, c])])
    assert int((state.token_ids[state.committed] == VOID).sum()) > 0, "fixture must commit a void cell"
    cache = model.build_cache(state)
    model.score_frontier(state, cache=cache)  # must not raise
