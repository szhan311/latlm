"""Smaller physical KV storage must retain the entire logical task grid."""
from copy import deepcopy

import pytest
import torch

from latlm.graph_decode import StaticLatticeDecoder
from latlm.lattice import pack_token_lines
from latlm.task_graph_decode import TaskLatticeDecoder
from test_task_graph_decode import SPECIALS, fixture_model


def packed_example(dense_prompt=False):
    prompts = [[3] * (62 if dense_prompt else 1), [4] * (62 if dense_prompt else 1), [], [], [], []]
    return pack_token_lines([*prompts, [5] * 62, [6] * 20],
        bos_token_id=SPECIALS.bos, sot_token_id=SPECIALS.sot,
        eol_token_id=SPECIALS.eol, void_token_id=SPECIALS.void)


@pytest.mark.parametrize('device,graph', [('cpu', False), ('cuda', False), ('cuda', True)])
@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('policy,threshold', [('fixed', float('inf')), ('defer', 0.), ('defer', 4.)])
@pytest.mark.parametrize('row_window', [None, 2])
def test_bounded_cache_keeps_all_outputs_histories_and_logits(device, graph, grouped, policy, threshold, row_window):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    model, _ = fixture_model(device)
    model.row_window = row_window
    packed = packed_example()
    opts = dict(graph=graph, fast_prefill=True, fast_schedule=True,
                batch_known_commits=grouped, single_query_raster=True)
    old = TaskLatticeDecoder(model, SPECIALS, **opts)
    new = TaskLatticeDecoder(model, SPECIALS, bounded_cache=True, **opts)
    a = old.prepare(packed, context_rows=6)
    b = new.prepare(packed, context_rows=6)
    assert b.slots < a.slots and b.width == a.width
    assert (b.rows, b.cols) == (a.rows, a.cols)
    kwargs = dict(policy=policy, width=2, threshold=threshold)
    logits_by_round = []
    def remember(state, frontier, logits, chosen):
        logits_by_round.append((list(frontier), logits.clone()))
    expected, stats = old.decode(packed, 6, observer=remember, **kwargs)
    for _ in range(2):
        observed, result = new.decode(packed, 6, **kwargs)
        assert stats == result
        for field in ('token_ids', 'committed', 'commit_rounds', 'legal_since'):
            assert torch.equal(getattr(expected, field), getattr(observed, field))
    index = 0
    def check(state, frontier, logits, chosen):
        nonlocal index
        expected_frontier, reference = logits_by_round[index]
        index += 1
        assert frontier == expected_frontier
        keep = [i for i in range(64) if i not in (60, 61, 63)]
        torch.testing.assert_close(logits[:, keep], reference[:, keep], atol=3e-5, rtol=3e-5)
    new.decode(packed, 6, observer=check, **kwargs)
    assert index == len(logits_by_round)
    assert b.next_slot <= b.trash


def test_capacity_depends_only_on_prompt_and_supplied_shape():
    model, _ = fixture_model('cpu')
    runner = TaskLatticeDecoder(model, SPECIALS, graph=False, bounded_cache=True)
    packed = packed_example()
    different_targets = deepcopy(packed)
    different_targets.targets[6:] = 17
    assert runner.decoder_key(packed, 6) == runner.decoder_key(different_targets, 6)
    rows, cols, capacity = runner.decoder_key(packed, 6)
    prefix = int((packed.targets[:6] != SPECIALS.void).sum())
    assert capacity >= prefix + (rows - 6) * cols
    model.void_token_id = None
    assert runner.decoder_key(packed, 6)[2] == rows * cols


def test_same_grid_different_prefixes_select_their_own_capacity():
    model, _ = fixture_model('cpu')
    short, long = packed_example(), packed_example(True)
    assert short.targets.shape == long.targets.shape
    runner = TaskLatticeDecoder(model, SPECIALS, graph=False, bounded_cache=True,
                               batch_known_commits=True, fast_prefill=True, fast_schedule=True)
    a = runner.prepare(short, context_rows=6)
    b = runner.prepare(long, context_rows=6)
    assert a is not b and a.trash < b.trash
    old = TaskLatticeDecoder(model, SPECIALS, graph=False, batch_known_commits=True)
    old.prepare(short)
    for packed in [short, long, short]:
        expected, es = old.decode(packed, 6, policy='fixed', width=2)
        actual, stats = runner.decode(packed, 6, policy='fixed', width=2)
        assert stats == es
        assert torch.equal(actual.token_ids, expected.token_ids)
        assert torch.equal(actual.commit_rounds, expected.commit_rounds)


def test_cache_overflow_raises_instead_of_writing_scratch():
    model, _ = fixture_model('cpu')
    core = StaticLatticeDecoder(model, 4, 4, cache_capacity=3)
    core.next_slot = 2
    before = core.valid.clone()
    with pytest.raises(ValueError, match='cache capacity'):
        core.round([], ([(1, 1), (1, 2)], [3, 4]))
    assert core.next_slot == 2 and torch.equal(core.valid, before)


def test_sequential_handle_and_invalid_context():
    model, _ = fixture_model('cpu')
    packed = packed_example()
    old = TaskLatticeDecoder(model, SPECIALS, graph=False, single_query_raster=True)
    new = TaskLatticeDecoder(model, SPECIALS, graph=False, single_query_raster=True, bounded_cache=True)
    old.prepare(packed)
    with pytest.raises(ValueError, match='context-row'):
        new.prepare(packed)
    new.prepare(packed, context_rows=6)
    a, sa = old.decode(packed, 6, policy='raster', width=1)
    b, sb = new.decode(packed, 6, policy='raster', width=1)
    assert sa == sb and torch.equal(a.token_ids, b.token_ids)
    shape = tuple(packed.targets.shape)
    assert new.raster_handles[shape].slots == old.raster_handles[shape].slots
