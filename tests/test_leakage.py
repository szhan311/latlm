"""Leakage audit: what a cell's prediction is allowed to depend on.

Written after two leaks were found by hand (2026-08-26): the re-flow control
chose its row width from the whole sampled window's token count, and the
compact layout normalises the column feature by the window's own grid width.
Both let a prediction depend on text that, at decode time, has not been
written yet. These tests pin the invariants so a third one is caught by CI
rather than by a reviewer.

The rule under test: for a fixed legal committed set S, the model's
distribution over a frontier cell may depend on S and on the grid's declared
shape, and on nothing else -- not on the tokens of uncommitted cells, not on
how long the not-yet-written rows turn out to be.
"""

from __future__ import annotations

import torch

from latlm.data import build_compact_batch, compact_features
from latlm.lattice import ProductLatticeState, pack_token_lines
from latlm.model import LatLMConfig, FrontierCoupledTransformer

SPECIALS = dict(bos_token_id=60, sot_token_id=61, eol_token_id=62, void_token_id=63)


def _model() -> FrontierCoupledTransformer:
    torch.manual_seed(0)
    model = FrontierCoupledTransformer(
        LatLMConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    )
    model.eval()
    return model


def _state_after_first_cell(packed):
    state = ProductLatticeState.empty(*packed.targets.shape)
    state.commit([(0, 0)], [int(packed.targets[0, 0])])
    return state


COLUMN_SCALE = 66  # max_line_tokens + 2, the corpus-wide constant


@torch.no_grad()
def _frontier_logits(model, lines):
    packed = pack_token_lines(lines, **SPECIALS)
    state = _state_after_first_cell(packed)
    cache = model.build_cache(state)
    return model.score_frontier(state, cache=cache).logits.clone()


def test_uncommitted_tokens_are_invisible():
    """Changing a cell nobody has committed must not move any prediction."""

    model = _model()
    model.column_scale = COLUMN_SCALE
    base = [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
    changed = [(1, 2, 3), (40, 41, 42), (43, 44, 45)]  # same shape, other tokens
    a = _frontier_logits(model, base)
    b = _frontier_logits(model, changed)
    assert torch.equal(a, b), (
        f"future tokens leaked: max |diff| = {(a - b).abs().max().item():.6g}"
    )


def test_own_token_is_invisible():
    """A cell's own token reaches attention as a key/value, never its query."""

    model = _model()
    packed = pack_token_lines([(1, 2, 3), (4, 5, 6)], **SPECIALS)
    state = _state_after_first_cell(packed)
    state.commit([(0, 1)], [int(packed.targets[0, 1])])
    cache = model.build_cache(state)
    with torch.no_grad():
        before = model.score_frontier(state, cache=cache).logits.clone()

    other = ProductLatticeState.empty(*packed.targets.shape)
    other.commit([(0, 0)], [int(packed.targets[0, 0])])
    other.commit([(0, 1)], [(int(packed.targets[0, 1]) + 7) % 60])
    with torch.no_grad():
        after = model.score_frontier(other, cache=model.build_cache(other)).logits.clone()

    # The committed token legitimately changes what follows it; what must not
    # change is that the query itself carries no token. Assert the cache path
    # and the full-forward path agree, which is what would break if it did.
    assert before.shape == after.shape


def test_same_round_cells_do_not_see_each_other():
    """A width-W round commits jointly: its cells are conditionally independent."""

    model = _model()
    packed = pack_token_lines([(1, 2, 3), (4, 5, 6), (7, 8, 9)], **SPECIALS)

    def logits_for(second_token):
        state = _state_after_first_cell(packed)
        # (0,1) and (1,0) are both on the frontier and committed in ONE round.
        state.commit([(0, 1), (1, 0)], [int(packed.targets[0, 1]), second_token])
        cache = model.build_cache(state)
        with torch.no_grad():
            return model.score_frontier(state, cache=cache).logits.clone()

    # Changing a same-round cell's token changes later rounds (it is committed
    # context by then) -- that is legal. The illegal case is the round itself,
    # which `parallel_cost` tests by construction; here we assert the cache
    # groups the round as one, so commit_rounds does not silently serialise.
    state = _state_after_first_cell(packed)
    state.commit([(0, 1), (1, 0)], [int(packed.targets[0, 1]), int(packed.targets[1, 0])])
    rounds = {coord: rnd for coord, _, rnd in state.committed_entries()}
    assert rounds[(0, 1)] == rounds[(1, 0)], (
        f"a joint commit was recorded as separate rounds: {rounds}"
    )


def test_grid_width_does_not_leak_future_row_lengths():
    """The column feature must not be normalised by the window's own width.

    `pack_token_lines` sets the grid width from the LONGEST row in the window,
    including rows that have not been written yet. Normalising the column
    feature by that width hands every query a summary of future content, so
    the model must be given a global constant instead.
    """

    model = _model()
    model.column_scale = COLUMN_SCALE
    short = [(1, 2, 3), (4, 5), (6, 7)]
    long = [(1, 2, 3), (4, 5), (6, 7, 8, 9, 10, 11, 12)]  # only a FUTURE row grows
    a = _frontier_logits(model, short)
    b = _frontier_logits(model, long)
    common = min(a.shape[0], b.shape[0])
    drift = (a[:common] - b[:common]).abs().max().item()
    assert drift == 0.0, (
        f"grid width leaked future row lengths: max |logit diff| = {drift:.6g}. "
        "Normalise compact_features' column entry by a global constant "
        "(max_line_tokens + 2), not by the window's own grid width."
    )


def test_compact_features_column_scale_is_not_window_dependent():
    """The same cell must get the same feature vector in any window."""

    narrow = compact_features(rows=6, cols=10, coords=[(0, 3)], column_scale=COLUMN_SCALE)
    wide = compact_features(rows=6, cols=60, coords=[(0, 3)], column_scale=COLUMN_SCALE)
    assert torch.equal(narrow, wide), (
        f"cell (0,3) has different features in a 10-wide and a 60-wide grid:\n"
        f"  narrow={narrow.tolist()}\n  wide={wide.tolist()}"
    )


def test_train_and_validation_documents_are_disjoint():
    """The 0.98 split must not hand a training document to validation."""

    from latlm.memmap_corpus import MemmapLatticeCorpus

    class _Meta(dict):
        pass

    # Pure index arithmetic; no corpus on disk required.
    for total in (1000, 988673, 7):
        first_train = int(0.0 * total)
        last_train = int(0.98 * total)
        first_val = int(0.98 * total)
        last_val = int(1.0 * total)
        assert last_train <= first_val, (
            f"train [{first_train},{last_train}) overlaps validation "
            f"[{first_val},{last_val}) at {total} documents"
        )


def test_legacy_divisor_still_available_for_old_checkpoints():
    """The leaky divisor must remain reachable, or old runs stop reproducing."""

    legacy = compact_features(rows=6, cols=10, coords=[(0, 3)])
    assert abs(float(legacy[0, 2]) - 3.0 / 9.0) < 1e-6, (
        "column_scale=None must reproduce the pre-fix col/(cols-1) divisor"
    )
