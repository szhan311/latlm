"""Known-token batching must preserve distinct commitment visibility."""
import pytest
import torch

from latlm.task_graph_decode import TaskLatticeDecoder
from latlm.task_graph_decode import load_prefix
from latlm.task_decode import prefill
from latlm.grouped_decode import GroupedLatticeDecoder
from test_task_graph_decode import SPECIALS, fixture_model


@pytest.mark.parametrize('device,graph', [('cpu', False), ('cuda', False), ('cuda', True)])
@pytest.mark.parametrize('policy,threshold', [('raster', float('inf')),
    ('fixed', float('inf')), ('defer', 0.), ('defer', 4.)])
@pytest.mark.parametrize('row_window', [None, 2])
@pytest.mark.parametrize('compact', [False, True])
def test_grouped_known_commits_preserve_query_logits_and_all_history(device, graph, policy, threshold, row_window, compact):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    model, packed = fixture_model(device); model.row_window = row_window
    options = dict(graph=graph,fast_prefill=True,fast_schedule=True,single_query_raster=True)
    old = TaskLatticeDecoder(model,SPECIALS,**options)
    new = TaskLatticeDecoder(model,SPECIALS,batch_known_commits=True,compact_slots=compact,**options)
    old.prepare(packed);new.prepare(packed,context_rows=2)
    kwargs = dict(policy=policy,width=3,threshold=threshold)
    expected, stats = old.decode(packed,2,**kwargs)
    for _ in range(2):
        observed,result = new.decode(packed,2,**kwargs)
        for name in ('token_ids','committed','commit_rounds','legal_since'):
            assert torch.equal(getattr(expected,name),getattr(observed,name))
        assert stats==result
    def compare(state,frontier,logits,chosen):
        expected=model.score_frontier(state,coords=frontier).logits.float()
        keep=[i for i in range(64) if i not in (60,61,63)]
        torch.testing.assert_close(logits[:,keep],expected[:,keep],atol=3e-5,rtol=3e-5)
    # Observed raster uses the full handle so also exercises grouping itself.
    new.decode(packed,2,observer=compare,**kwargs)


@pytest.mark.parametrize('device', ['cpu','cuda'])
@pytest.mark.parametrize('steps', [2,4])
def test_grouped_multicell_visibility_and_long_prefix_fallback(device,steps):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    model,packed=fixture_model(device)
    state,initial=prefill(model,packed,2)
    cache=initial;groups=[]
    for index in range(steps):
        cells=state.frontier()[:2]
        if not cells:break
        values=[SPECIALS.sot if c==0 else 10+index for _,c in cells]
        cache=model.append_committed(cache,state,cells,values)
        state.commit(cells,values);groups.append((cells,values))
    assert any(len(cells)>1 for cells,_ in groups)
    core=GroupedLatticeDecoder(model,*state.shape)
    load_prefix(core,initial)
    front=state.frontier()
    expected=model.score_frontier(state,cache=cache,coords=front).logits
    actual=core.round_groups(front,groups)
    torch.testing.assert_close(actual,expected,atol=3e-5,rtol=3e-5)
    assert core.next_slot==cache.num_tokens
    for a,b in zip(core.K+core.V,list(cache.keys)+list(cache.values)):
        torch.testing.assert_close(a[:,:,:core.next_slot],b,atol=3e-5,rtol=3e-5)
