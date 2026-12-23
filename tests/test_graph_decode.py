"""The fused one-pass static decoder equals the reference path
(`score_frontier`); the static causal decoder equals the twin's cached step."""

from __future__ import annotations

import torch

from latlm.ar_baseline import ARConfig, CausalLM
from latlm.graph_decode import StaticCausalDecoder, decode_free_fused
from latlm.model import LatLMConfig, FrontierCoupledTransformer
from latlm.pretraining import StructuralTokens

SPECIALS = StructuralTokens(bos=60, sot=61, eol=62, void=63)


def _model():
    torch.manual_seed(0)
    m = FrontierCoupledTransformer(LatLMConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2, d_ff=64))
    m.column_scale = 66
    m.void_token_id = SPECIALS.void
    m.lm_head.weight.data[SPECIALS.eol] *= 3
    return m.eval()


def test_fused_matches_reference_under_every_policy():
    for policy, extra in (("raster", {}), ("lclm", {}), ("defer", {"threshold": 2.0})):
        model = _model()
        worst = [0.0]

        def compare(state, frontier, fast):
            cache = model.build_cache(state)
            ref = model.score_frontier(state, cache=cache, coords=frontier).logits.float()
            worst[0] = max(worst[0], float((ref - fast).abs().max()))

        state, stats = decode_free_fused(
            model, SPECIALS, rows=4, cols=7, width=3, policy=policy, temperature=1.0,
            generator=torch.Generator().manual_seed(2), seed_tokens=[5, 6], on_round=compare, **extra)
        assert worst[0] < 1e-4, (policy, worst[0])
        assert state.is_complete


def test_static_causal_matches_cached_step():
    torch.manual_seed(0)
    model = CausalLM(64, ARConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64)).eval()
    prompt = torch.tensor([[60, 61, 5, 6, 7]])
    tokens = [8, 9, 10, 11]
    cache = model.empty_cache()
    with torch.no_grad():
        ref = [model.step(prompt, cache, offset=0)[:, -1].float()]
        for i, t in enumerate(tokens):
            ref.append(model.step(torch.tensor([[t]]), cache, offset=prompt.shape[1] + i)[:, -1].float())
    dec = StaticCausalDecoder(model, capacity=16)
    fast = [dec.prefill(prompt)] + [dec.step(t) for t in tokens]
    for r, f in zip(ref, fast):
        assert float((r - f).abs().max()) < 1e-4


def test_structural_tokens_are_never_sampled():
    """<bos>/<sot>/<void> are placed by the state machine; even a model that
    prefers them cannot emit one (their logits are masked before sampling)."""

    model = _model()
    model.lm_head.weight.data[SPECIALS.void] *= 20
    model.lm_head.weight.data[SPECIALS.sot] *= 20
    state, stats = decode_free_fused(model, SPECIALS, rows=4, cols=7, width=3, policy="lclm",
                                     temperature=1.0, generator=torch.Generator().manual_seed(5))
    generated = state.token_ids[state.committed & (torch.arange(7)[None, :] > 0)]
    assert not (generated == SPECIALS.bos).any() and not (generated == SPECIALS.sot).any()
    # voids present only as padding behind an <eol>
    for r in range(state.rows):
        row = state.token_ids[r].tolist()
        if SPECIALS.void in row:
            first_void = row.index(SPECIALS.void)
            assert row[first_void - 1] == SPECIALS.eol and all(t == SPECIALS.void for t in row[first_void:])


def test_a_reused_decoder_reproduces_the_decode():
    model = _model()
    kw = dict(rows=4, cols=7, width=3, policy="lclm", temperature=1.0, seed_tokens=[5, 6])
    a, stats = decode_free_fused(model, SPECIALS, generator=torch.Generator().manual_seed(9), **kw)
    b, _ = decode_free_fused(model, SPECIALS, generator=torch.Generator().manual_seed(9), decoder=stats["decoder"], **kw)
    assert torch.equal(a.token_ids, b.token_ids)


def test_graph_replay_matches_eager_on_cuda():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    model = _model().cuda()
    kw = dict(rows=6, cols=12, width=4, policy="defer", threshold=2.0, seed_tokens=[5, 6], temperature=1.0)
    a, _ = decode_free_fused(model, SPECIALS, generator=torch.Generator(device="cuda").manual_seed(3), **kw)
    b, sb = decode_free_fused(model, SPECIALS, generator=torch.Generator(device="cuda").manual_seed(3), graph=True, **kw)
    c, _ = decode_free_fused(model, SPECIALS, generator=torch.Generator(device="cuda").manual_seed(3), graph=True,
                             decoder=sb["decoder"], **kw)
    assert torch.equal(a.token_ids, b.token_ids) and torch.equal(b.token_ids, c.token_ids)


def test_trace_records_every_round():
    class Tok:
        def decode(self, ids):
            return f"<{ids[0]}>"

    model = _model()
    trace = []
    state, stats = decode_free_fused(model, SPECIALS, rows=4, cols=7, width=3, policy="lclm", temperature=1.0,
                                     generator=torch.Generator().manual_seed(2), trace=trace, tokenizer=Tok())
    assert len(trace) == stats["rounds"] and trace[-1]["cells"] == stats["cells"]
    assert sum(c["committed"] for t in trace for c in t["candidates"]) == stats["cells"]
    assert set(trace[0]["candidates"][0]) == {"row", "col", "token", "entropy", "committed"}
