"""Prefix execution must preserve all keys, masks and downstream histories."""
from copy import deepcopy

import pytest
import torch

from latlm.task_decode import prefill
from latlm.task_graph_decode import TaskLatticeDecoder
from test_task_graph_decode import SPECIALS, fixture_model


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('context', [1, 2, 3])
@pytest.mark.parametrize('window,drop_void,scale', [(None, True, None), (1, False, 66), (3, True, 66)])
def test_every_prefix_layer_matches_reference(device, context, window, drop_void, scale):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    model, packed = fixture_model(device)
    model.row_window = window
    model.void_token_id = SPECIALS.void if drop_void else None
    model.column_scale = scale
    old_state, old = prefill(model, packed, context, fast_state=True, cache_only=True)
    state, new = prefill(model, packed, context, fast_state=True, cache_only=True, fused=True)
    assert old.num_tokens == new.num_tokens
    assert torch.equal(old.key_rows, new.key_rows)
    for a, b in zip((*old.keys, *old.values), (*new.keys, *new.values)):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)
    for field in ['token_ids', 'committed', 'commit_rounds', 'legal_since']:
        assert torch.equal(getattr(old_state, field), getattr(state, field))


@pytest.mark.parametrize('device,graph', [('cpu', False), ('cuda', False), ('cuda', True)])
@pytest.mark.parametrize('policy,threshold', [('raster', float('inf')), ('fixed', float('inf')),
                                             ('defer', 0.), ('defer', 4.)])
def test_decode_logits_outputs_and_histories_match(device, graph, policy, threshold):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    model, packed = fixture_model(device)
    opts = dict(graph=graph, fast_prefill=True, fast_schedule=True,
                single_query_raster=True, batch_known_commits=True, bounded_cache=True)
    old = TaskLatticeDecoder(model, SPECIALS, **opts)
    new = TaskLatticeDecoder(model, SPECIALS, fused_prefill=True, **opts)
    old.prepare(packed, context_rows=2)
    new.prepare(packed, context_rows=2)
    kwargs = dict(policy=policy, width=1 if policy=='raster' else 3, threshold=threshold)
    reference = []
    def remember(state, frontier, logits, chosen):
        reference.append((list(frontier), logits.clone()))
    expected, expected_stats = old.decode(packed, 2, observer=remember, **kwargs)
    for _ in range(2):
        actual, stats = new.decode(packed, 2, **kwargs)
        assert expected_stats == stats
        for field in ['token_ids', 'committed', 'commit_rounds', 'legal_since']:
            assert torch.equal(getattr(expected, field), getattr(actual, field))
    index = 0
    def compare(state, frontier, logits, chosen):
        nonlocal index
        coords, values = reference[index]
        index += 1
        assert coords == frontier
        torch.testing.assert_close(values, logits, atol=3e-5, rtol=3e-5)
    new.decode(packed, 2, observer=compare, **kwargs)
    assert index == len(reference)


def test_prefix_ignores_future_answers_and_recomputes_changed_prompt():
    model, packed = fixture_model('cpu')
    original = prefill(model, packed, 2, fast_state=True, fused=True)[1]
    changed = deepcopy(packed)
    changed.targets[2:] = 19
    future = prefill(model, changed, 2, fast_state=True, fused=True)[1]
    for a, b in zip((*original.keys, *original.values), (*future.keys, *future.values)):
        assert torch.equal(a, b)
    changed.targets[0, 1] = 22
    prompt = prefill(model, changed, 2, fast_state=True, fused=True)[1]
    reference = prefill(model, changed, 2, fast_state=True)[1]
    assert any(not torch.equal(a, b) for a, b in zip(original.keys, prompt.keys))
    for a, b in zip((*reference.keys, *reference.values), (*prompt.keys, *prompt.values)):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)


def test_fused_prefix_rejects_training_and_changed_precision():
    model, packed = fixture_model('cpu')
    model.train()
    with pytest.raises(ValueError, match='evaluation-mode FP32'):
        prefill(model, packed, 2, fused=True)
    model.eval().double()
    with pytest.raises(ValueError, match='evaluation-mode FP32'):
        prefill(model, packed, 2, fused=True)
