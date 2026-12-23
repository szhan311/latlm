"""Transport coalescing must leave every graph input and result unchanged."""
import pytest
import torch

from latlm.task_graph_decode import TaskLatticeDecoder
from test_task_graph_decode import SPECIALS, fixture_model


@pytest.mark.parametrize('device,graph', [('cpu', False), ('cuda', False), ('cuda', True)])
@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('policy,threshold', [('raster', float('inf')), ('fixed', float('inf')),
                                             ('defer', 0.), ('defer', 4.)])
def test_exact_outputs_logits_and_repeated_histories(device, graph, grouped, policy, threshold):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    model, packed = fixture_model(device)
    options = dict(graph=graph, fast_prefill=True, fast_schedule=True, single_query_raster=True,
                   bounded_cache=True, batch_known_commits=grouped)
    old = TaskLatticeDecoder(model, SPECIALS, **options)
    new = TaskLatticeDecoder(model, SPECIALS, packed_inputs=True, **options)
    old.prepare(packed, context_rows=2)
    new.prepare(packed, context_rows=2)
    kwargs = dict(policy=policy, width=1 if policy=='raster' else 3, threshold=threshold)
    reference=[]
    def remember(state, frontier, logits, chosen):
        reference.append((list(frontier), logits.clone()))
    expected, expected_stats=old.decode(packed, 2, observer=remember, **kwargs)
    for _ in range(3):
        actual, stats=new.decode(packed, 2, **kwargs)
        assert expected_stats==stats
        for field in ['token_ids','committed','commit_rounds','legal_since']:
            assert torch.equal(getattr(expected,field),getattr(actual,field))
    index=0
    def compare(state, frontier, logits, chosen):
        nonlocal index
        coords, values=reference[index]
        index+=1
        assert coords==frontier
        assert torch.equal(values, logits)
    new.decode(packed, 2, observer=compare, **kwargs)
    assert index==len(reference)
    for core in [*new.handles.values(),*new.raster_handles.values()]:
        # An unused prepared raster graph has never copied its host inputs.
        if core.input_transfer is None or core.next_slot == 0: continue
        if device=='cuda': torch.cuda.synchronize()
        assert core.input_transfer.host.is_pinned()==(device=='cuda')
        assert len({v.untyped_storage().data_ptr() for v in core.h.values()})==1
        for name,host in core.h.items():
            assert torch.equal(getattr(core,name).cpu(),host)


@pytest.mark.parametrize('device,graph', [('cpu', False), ('cuda', True)])
def test_combined_prefix_and_transport_retains_history(device, graph):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    model, packed=fixture_model(device)
    opts=dict(graph=graph,fast_prefill=True,fast_schedule=True,batch_known_commits=True,
              bounded_cache=True,fused_prefill=True)
    old=TaskLatticeDecoder(model,SPECIALS,**opts)
    new=TaskLatticeDecoder(model,SPECIALS,packed_inputs=True,**opts)
    old.prepare(packed,context_rows=2);new.prepare(packed,context_rows=2)
    for threshold in [0.,4.,float('inf')]:
        a,sa=old.decode(packed,2,policy='defer',width=3,threshold=threshold)
        b,sb=new.decode(packed,2,policy='defer',width=3,threshold=threshold)
        assert sa==sb
        for field in ['token_ids','committed','commit_rounds','legal_since']:
            assert torch.equal(getattr(a,field),getattr(b,field))
