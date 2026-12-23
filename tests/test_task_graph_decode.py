import pytest
import torch

from latlm.ar_baseline import ARConfig, CausalLM
from latlm.ar_finetune import generate
from latlm.lattice import pack_token_lines
from latlm.model import LatLMConfig, FrontierCoupledTransformer
from latlm.pretraining import StructuralTokens
from latlm.task_decode import decode, prefill, structural_mask
from latlm.task_graph_decode import TaskARDecoder, TaskLatticeDecoder

SPECIALS = StructuralTokens(bos=60, sot=61, eol=62, void=63)


def fixture_model(device):
    torch.manual_seed(17)
    model = FrontierCoupledTransformer(LatLMConfig(vocab_size=64, d_model=32,
              n_heads=2, n_layers=2, d_ff=64)).to(device).eval()
    model.void_token_id = SPECIALS.void
    model.row_window = 6
    packed = pack_token_lines([[3, 4], [], [5, 6, 7], [8]], bos_token_id=SPECIALS.bos,
              sot_token_id=SPECIALS.sot, eol_token_id=SPECIALS.eol, void_token_id=SPECIALS.void)
    return model, packed


@pytest.mark.parametrize("column_scale", [None, 66])
@pytest.mark.parametrize("policy,threshold", [("raster", float("inf")),
    ("fixed", float("inf")), ("defer", 0.0), ("defer", 4.0)])
def test_task_lattice_preserves_reference_outputs_and_histories(column_scale, policy, threshold):
    model, packed = fixture_model("cpu")
    model.column_scale = column_scale
    prefix = prefill(model, packed, 2)
    expected, rounds = decode(model, prefix, packed, structural_mask(packed, SPECIALS),
        policy=policy, width=3, threshold=threshold, free_rows=True, specials=SPECIALS)
    runner = TaskLatticeDecoder(model, SPECIALS, graph=False)
    runner.prepare(packed)
    worst = []
    def check(state, frontier, logits, chosen):
        ref = model.score_frontier(state, coords=frontier).logits.float()
        keep = [i for i in range(64) if i not in (60, 61, 63)]
        worst.append(float((ref[:, keep] - logits[:, keep]).abs().max()))
    actual, stats = runner.decode(packed, 2, policy=policy, width=3, threshold=threshold, observer=check)
    torch.testing.assert_close(actual.token_ids, expected.token_ids)
    torch.testing.assert_close(actual.commit_rounds, expected.commit_rounds)
    assert stats["rounds"] == rounds and max(worst) < 1e-4
    if policy == "defer" and threshold == 0:
        assert stats["fallback_rounds"] == rounds
        assert stats["cells"] == rounds
    repeated, repeat_stats = runner.decode(packed, 2, policy=policy, width=3, threshold=threshold)
    torch.testing.assert_close(repeated.token_ids, actual.token_ids)
    assert repeat_stats == stats


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_static_task_ar_preserves_reference(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(17)
    model = CausalLM(64, ARConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64)).to(device).eval()
    prompt = [SPECIALS.bos, SPECIALS.sot, 4, 5, SPECIALS.eol]
    expected = generate(model, prompt, 2, SPECIALS, torch.device(device), max_tokens=12)
    runner = TaskARDecoder(model, SPECIALS, graph=device == "cuda")
    runner.prepare(32)
    for _ in range(2):
        assert runner.decode(prompt, 2, 12, capacity=32) == expected


@pytest.mark.parametrize("policy,collect_entropy", [("raster", False), ("raster", True),
                                                  ("fixed", False), ("defer", False)])
def test_single_query_option_preserves_outputs_histories_and_calibration(policy, collect_entropy):
    model, packed = fixture_model("cpu")
    baseline = TaskLatticeDecoder(model, SPECIALS, graph=False)
    optimized = TaskLatticeDecoder(model, SPECIALS, graph=False, single_query_raster=True)
    baseline.prepare(packed)
    optimized.prepare(packed)
    expected_entropy, actual_entropy = [], []
    expected, expected_stats = baseline.decode(packed, 2, policy=policy, width=3, threshold=4.0,
        collect=expected_entropy if collect_entropy else None)
    for _ in range(2):
        actual_entropy.clear()
        actual, actual_stats = optimized.decode(packed, 2, policy=policy, width=3, threshold=4.0,
            collect=actual_entropy if collect_entropy else None)
        torch.testing.assert_close(actual.token_ids, expected.token_ids)
        torch.testing.assert_close(actual.commit_rounds, expected.commit_rounds)
        assert actual_stats == expected_stats
        assert actual_entropy == expected_entropy


def test_task_lattice_cuda_graph_matches_eager():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model, packed = fixture_model("cuda")
    eager = TaskLatticeDecoder(model, SPECIALS, graph=False)
    graph = TaskLatticeDecoder(model, SPECIALS, graph=True)
    eager.prepare(packed)
    graph.prepare(packed)
    for policy, threshold in [("fixed", float("inf")), ("defer", 0.0), ("defer", 4.0)]:
        a, sa = eager.decode(packed, 2, policy=policy, width=3, threshold=threshold)
        b, sb = graph.decode(packed, 2, policy=policy, width=3, threshold=threshold)
        torch.testing.assert_close(a.token_ids, b.token_ids)
        torch.testing.assert_close(a.commit_rounds, b.commit_rounds)
        assert sa == sb


@pytest.mark.parametrize("context_rows", [1, 2, 3])
def test_fast_prefill_preserves_every_state_field_and_cache(context_rows):
    model, packed = fixture_model("cpu")
    expected, old_cache = prefill(model, packed, context_rows)
    actual, new_cache = prefill(model, packed, context_rows, fast_state=True, cache_only=True)
    for field in ("token_ids", "committed", "commit_rounds", "legal_since"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
    assert old_cache.num_tokens == new_cache.num_tokens
    torch.testing.assert_close(old_cache.key_rows, new_cache.key_rows, rtol=0, atol=0)
    for a, b in zip((*old_cache.keys, *old_cache.values), (*new_cache.keys, *new_cache.values)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("compact,fast", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("policy,threshold", [("raster", float("inf")), ("fixed", float("inf")),
                                           ("defer", 0.0), ("defer", 4.0)])
def test_compact_slots_and_fast_prefill_preserve_task_semantics(compact, fast, policy, threshold):
    model, packed = fixture_model("cpu")
    old = TaskLatticeDecoder(model, SPECIALS, graph=False, single_query_raster=True)
    new = TaskLatticeDecoder(model, SPECIALS, graph=False, single_query_raster=True,
                            compact_slots=compact, fast_prefill=fast)
    old.prepare(packed)
    new.prepare(packed, context_rows=2)
    expected, es = old.decode(packed, 2, policy=policy, width=3, threshold=threshold)
    for _ in range(2):
        actual, stats = new.decode(packed, 2, policy=policy, width=3, threshold=threshold)
        for field in ("token_ids", "committed", "commit_rounds", "legal_since"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field))
        assert stats == es


@pytest.mark.parametrize("policy,threshold", [("raster", float("inf")), ("fixed", float("inf")),
                                           ("defer", 0.0), ("defer", 4.0)])
def test_incremental_schedule_preserves_task_outputs_and_history(policy, threshold):
    model, packed = fixture_model("cpu")
    old = TaskLatticeDecoder(model, SPECIALS, graph=False, fast_prefill=True)
    new = TaskLatticeDecoder(model, SPECIALS, graph=False, fast_prefill=True, fast_schedule=True)
    old.prepare(packed); new.prepare(packed)
    kwargs = dict(policy=policy, width=3, threshold=threshold)
    expected, stats = old.decode(packed, 2, **kwargs)
    for _ in range(2):
        actual, observed = new.decode(packed, 2, **kwargs)
        for field in ("token_ids", "committed", "commit_rounds", "legal_since"):
            assert torch.equal(getattr(actual, field), getattr(expected, field))
        assert stats == observed
