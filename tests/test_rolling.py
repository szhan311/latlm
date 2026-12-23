"""Rolling rows: the sampler never has more than `active` rows in progress,
the translation-invariant row feature, and the static decoder's rolling
decode (row window + active-row cap) equals the reference path."""

from __future__ import annotations

import pytest
import torch

from latlm.data import compact_features, sample_packed_lattice
from latlm.graph_decode import decode_free_fused
from latlm.lattice import pack_token_lines
from latlm.model import LatLMConfig, FrontierCoupledTransformer
from latlm.pretraining import StructuralTokens, sample_trajectory_from_packed

SPECIALS = StructuralTokens(bos=60, sot=61, eol=62, void=63)
KW = dict(bos_token_id=60, sot_token_id=61, eol_token_id=62, void_token_id=63)


def _rows_in_progress(state, packed, active):
    """Rows whose column 1 is committed but whose <eol> is not, along the
    recorded trajectory; must never exceed `active`."""

    end_col = 1 + packed.content_mask.long().sum(1)
    rounds = state.commit_rounds
    worst = 0
    for t in range(int(rounds.max()) + 1):
        done = state.committed & (rounds <= t)
        started = done[:, 1]
        ended = torch.tensor([bool(done[r, int(end_col[r])]) for r in range(state.rows)])
        worst = max(worst, int((started & ~ended).sum()))
    return worst


def test_sampler_caps_rows_in_progress():
    packed = pack_token_lines([(1, 2, 3, 4), (5,), (6, 7, 8), (9, 10), (11, 12, 13, 14, 15), (16,)], **KW)
    for schedule in ("row", "column", "diagonal", "lclm", "random", "mixed"):
        for seed in range(3):
            example, _ = sample_trajectory_from_packed(packed, torch.Generator().manual_seed(seed),
                                                       schedules=(schedule,), max_active_rows=2)
            assert example.state.is_complete
            assert _rows_in_progress(example.state, packed, 2) <= 2, schedule
    free, _ = sample_trajectory_from_packed(packed, torch.Generator().manual_seed(0), schedules=("diagonal",))
    assert _rows_in_progress(free.state, packed, 6) > 2  # the cap changes something


def test_row_feature_modes():
    legacy = compact_features(6, 10, [(3, 2)], 66)
    invariant = compact_features(6, 10, [(3, 2)], 66, row_scale=0)
    constant = compact_features(6, 10, [(3, 2)], 66, row_scale=12)
    assert abs(float(legacy[0, 1]) - 3 / 5) < 1e-6 and float(invariant[0, 1]) == 0.0 and abs(float(constant[0, 1]) - 0.25) < 1e-6
    # translation invariance: the same cell shape in a 40-row grid, 30 rows lower
    assert torch.equal(invariant, compact_features(40, 10, [(33, 2)], 66, row_scale=0))


def _model():
    torch.manual_seed(0)
    m = FrontierCoupledTransformer(LatLMConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2, d_ff=64))
    m.column_scale = 66
    m.row_scale = 0
    m.row_window = 3
    m.void_token_id = SPECIALS.void
    m.lm_head.weight.data[SPECIALS.eol] *= 3
    return m.eval()


def test_rolling_decode_matches_reference_and_respects_the_cap():
    model = _model()
    worst, over = [0.0], [0]

    def compare(state, frontier, fast):
        ref = model.score_frontier(state, cache=model.build_cache(state), coords=frontier).logits.float()
        worst[0] = max(worst[0], float((ref - fast).abs().max()))
        started = state.committed[:, 1]
        # finished = <eol> committed, or the row ran into the grid's last column
        ended = torch.tensor([bool((state.token_ids[r] == SPECIALS.eol).any()) or bool(state.committed[r, -1])
                              for r in range(state.rows)])
        over[0] = max(over[0], int((started & ~ended).sum()))

    state, stats = decode_free_fused(model, SPECIALS, rows=8, cols=7, width=3, policy="lclm", temperature=1.0,
                                     generator=torch.Generator().manual_seed(2), seed_tokens=[5], active_rows=3,
                                     on_round=compare)
    assert state.is_complete and worst[0] < 1e-4 and over[0] <= 3


def test_rolling_graph_matches_eager_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    model = _model().cuda()
    kw = dict(rows=10, cols=8, width=3, policy="defer", threshold=2.0, temperature=1.0, seed_tokens=[5], active_rows=3)
    a, _ = decode_free_fused(model, SPECIALS, generator=torch.Generator(device="cuda").manual_seed(3), **kw)
    b, _ = decode_free_fused(model, SPECIALS, generator=torch.Generator(device="cuda").manual_seed(3), graph=True, **kw)
    assert torch.equal(a.token_ids, b.token_ids)
