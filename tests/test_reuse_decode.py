"""State reuse must preserve deferred cells, cache contents and graph replay."""

import pytest
import torch

from latlm.data import compact_features
from latlm.graph_decode import decode_free_fused
from latlm.lattice import ProductLatticeState
from latlm.reuse_decode import ReuseLatticeDecoder, reuse_forward
from test_graph_decode import SPECIALS, _model


@pytest.mark.parametrize("policy", ["raster", "lclm", "defer"])
@pytest.mark.parametrize("row_window", [None, 3])
def test_reuse_matches_reference_and_fused(policy, row_window):
    model = _model()
    model.row_window = row_window
    dec = ReuseLatticeDecoder(model, 4, 9)
    kw = dict(rows=4, cols=9, width=3, policy=policy, threshold=3.9,
              temperature=1.0, seed_tokens=[5, 6])
    def compare(state, frontier, fast):
        ref = model.score_frontier(state, coords=frontier).logits
        torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-5)
    ref, _ = decode_free_fused(model, SPECIALS, generator=torch.Generator().manual_seed(7), **kw)
    for _ in range(2):
        got, _ = decode_free_fused(model, SPECIALS, decoder=dec, on_round=compare,
                                  generator=torch.Generator().manual_seed(7), **kw)
        assert torch.equal(ref.token_ids, got.token_ids)


@torch.no_grad()
def test_batched_reuse_with_different_commit_subsets():
    model = _model()
    B, Q, C, L, H, D = 3, 4, 4, 40, 2, 16
    keys = [torch.zeros(B, H, L, D) for _ in model.layers]
    values = [torch.zeros_like(k) for k in keys]
    hidden = [torch.zeros(B, Q, H * D) for _ in model.layers]
    valid = torch.zeros(B, L, dtype=torch.bool)
    states, counts, cached_coords = [], [], []
    for b in range(B):
        state = ProductLatticeState.empty(4, 9)
        state.commit([(0, 0)], [SPECIALS.bos])
        for c in range(1, b + 2):
            state.commit([(0, c)], [5 + c])
        for r in range(1, 4):
            state.commit([(r, 0)], [SPECIALS.sot])
        cache = model.build_cache(state)
        for i in range(len(keys)):
            keys[i][b, :, :cache.num_tokens] = cache.keys[i][0]
            values[i][b, :, :cache.num_tokens] = cache.values[i][0]
        valid[b, :cache.num_tokens] = True
        states.append(state)
        counts.append(cache.num_tokens)
        cached_coords.append([c for c, _, _ in state.committed_entries()])
    pending = [([], [], []) for _ in states]
    for step in range(8):
        feats = torch.zeros(B, Q, model.feature_dim)
        coords = torch.zeros(B, Q, 2, dtype=torch.long)
        c_coords = torch.zeros(B, C, 2, dtype=torch.long)
        tokens = torch.zeros(B, C, dtype=torch.long)
        sources = torch.zeros(B, C, dtype=torch.long)
        slots = torch.arange(L - C, L).expand(B, C).clone()
        fronts = []
        for b, state in enumerate(states):
            front = state.frontier()
            fronts.append(front)
            n = len(front)
            feats[b, :n] = compact_features(4, 9, front, model.column_scale)
            coords[b, :n] = torch.tensor(front)
            pc, pt, ps = pending[b]
            if pc:
                n = len(pc)
                c_coords[b, :n] = torch.tensor(pc)
                tokens[b, :n] = torch.tensor(pt)
                sources[b, :n] = torch.tensor(ps)
                slots[b, :n] = torch.arange(counts[b], counts[b] + n)
                valid[b, counts[b]:counts[b] + n] = True
                counts[b] += n
                cached_coords[b].extend(pc)
        got = reuse_forward(model, q_feats=feats, q_coords=coords, c_coords=c_coords,
                            c_tokens=tokens, c_slots=slots, c_source=sources, keys=keys,
                            values=values, hidden=hidden, mask=valid[:, None, None], dtype=torch.float32)
        for b, (state, front) in enumerate(zip(states, fronts)):
            cache = model.build_cache(state)
            ref = model.score_frontier(state, cache=cache).logits
            torch.testing.assert_close(got[b, :len(front)], ref, atol=1e-5, rtol=1e-5)
            ref_order = {c: j for j, (c, _, _) in enumerate(state.committed_entries())}
            index = [ref_order[c] for c in cached_coords[b]]
            for i in range(len(keys)):
                torch.testing.assert_close(keys[i][b, :, :counts[b]], cache.keys[i][0, :, index], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(values[i][b, :, :counts[b]], cache.values[i][0, :, index], atol=1e-5, rtol=1e-5)
            # Different subsets AND commit ordering across requests and rounds.
            chosen = list(range(len(front)))[(step + b) % 2::2] or [0]
            chosen.reverse()
            pc = [front[j] for j in chosen]
            pt = [10 + (step + b + j) % 20 for j in chosen]
            state.commit(pc, pt)
            pending[b] = pc, pt, chosen


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_reuse_cuda_graph():
    model = _model().cuda()
    kw = dict(rows=4, cols=9, width=3, policy="defer", threshold=3.9,
              seed_tokens=[5, 6], temperature=1.0)
    graph = ReuseLatticeDecoder(model, 4, 9)
    a, _ = decode_free_fused(model, SPECIALS, reuse_queries=True,
                            generator=torch.Generator(device="cuda").manual_seed(7), **kw)
    for _ in range(2):
        b, _ = decode_free_fused(model, SPECIALS, decoder=graph, graph=True,
                                generator=torch.Generator(device="cuda").manual_seed(7), **kw)
        assert torch.equal(a.token_ids, b.token_ids)
