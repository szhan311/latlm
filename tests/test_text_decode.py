import pytest
import torch
import torch.nn.functional as F
from types import SimpleNamespace

from latlm.ar_baseline import ARConfig, CausalLM
from latlm.data import build_compact_batch
from latlm.lattice import ProductLatticeState, pack_token_lines
from latlm.model import LatLMConfig, FrontierCoupledTransformer
from latlm.pretraining import StructuralTokens
from latlm.task_decode import cache_from_state
from latlm.graph_decode import StaticLatticeDecoder
from latlm.text_decode import TextARDecoder, TextLatticeDecoder, blank_grid


SP = StructuralTokens(bos=28, sot=29, eol=30, void=31)


def fixture():
    torch.manual_seed(9)
    model = FrontierCoupledTransformer(LatLMConfig(vocab_size=32,d_model=32,n_heads=2,n_layers=2,d_ff=64)).eval()
    model.void_token_id=SP.void; model.column_scale=8
    packed = pack_token_lines([[1,2,3,4,5,6],[],[7,8]],bos_token_id=28,sot_token_id=29,eol_token_id=30,void_token_id=31)
    return model,packed


def test_batched_arbitrary_prefix_cache_matches_original_graph_seed():
    model,packed = fixture()
    state = ProductLatticeState.empty(*packed.targets.shape)
    state.commit([(0,0)],[SP.bos])
    for c,t in enumerate([1,2],1):state.commit([(0,c)],[t])
    for r in [1,2]:state.commit([(r,0)],[SP.sot])
    cache = cache_from_state(model,blank_grid(3,8,SP),state)
    core = StaticLatticeDecoder(model,3,8)
    core.seed(state)
    assert core.next_slot==cache.num_tokens
    for actual,expected in zip(core.K+core.V,list(cache.keys)+list(cache.values)):
        torch.testing.assert_close(actual[:,:,:cache.num_tokens],expected,rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize("policy,threshold",[("raster",0),("fixed",0),("defer",0),("defer",10),("stagger",0)])
def test_text_teacher_forcing_matches_dense_loss_of_identical_history(policy,threshold):
    model,packed = fixture()
    runner=TextLatticeDecoder(model,SP,rows=3,cols=8,flash=False,graph=False,optimized=False)
    result=runner.decode([1,2],policy=policy,width=3,threshold=threshold,teacher=packed)
    assert torch.equal(result.state.token_ids,packed.targets)
    assert result.content_tokens==6
    assert all(result.ended) and result.capped_rows==0
    mask=packed.content_mask.clone();mask[0,:3]=False
    # Scoring uses a completed history; TrainingExample's constructor is for
    # unfinished training states, while the batch builder accepts this view.
    example=SimpleNamespace(state=result.state,targets=packed.targets,content_mask=mask)
    batch=build_compact_batch([example],column_scale=model.column_scale,drop_void=SP.void)
    with torch.no_grad():
        logits=model(batch)
    loss=F.cross_entropy(logits.transpose(1,2),batch.targets,ignore_index=-100,reduction='none')
    expected=float(loss[batch.content_targets & batch.is_query & batch.valid].sum())
    assert result.nll==pytest.approx(expected,abs=1e-5)


def test_ar_teacher_forcing_matches_dense_conditional_content_loss():
    torch.manual_seed(3)
    model=CausalLM(32,ARConfig(d_model=32,n_heads=2,n_layers=2,d_ff=64)).eval()
    _,packed=fixture()
    runner=TextARDecoder(model,SP,rows=3,cols=8,flash=False,graph=False,optimized=False)
    result=runner.decode([1,2],teacher=packed)
    tokens=[SP.bos,SP.sot,1,2,3,4,5,6,SP.eol,SP.eol,7,8,SP.eol]
    flags=[False,False,False,False,True,True,True,True,False,False,True,True,False]
    with torch.no_grad():logits=model(torch.tensor([tokens[:-1]]))
    loss=F.cross_entropy(logits.transpose(1,2),torch.tensor([tokens[1:]]),reduction='none')
    expected=float(loss[torch.tensor([flags[1:]])].sum())
    assert result.nll==pytest.approx(expected,abs=1e-5)
    assert result.content_tokens==6 and all(result.ended)


def test_free_generation_resets_cache_after_an_unrelated_teacher_request():
    model,packed=fixture()
    runner=TextLatticeDecoder(model,SP,rows=3,cols=8,flash=False,graph=False,optimized=False)
    before=runner.decode([1,2],policy='defer',width=3,threshold=2,temperature=0)
    runner.decode([1,2],policy='fixed',width=3,teacher=packed)
    after=runner.decode([1,2],policy='defer',width=3,threshold=2,temperature=0)
    assert torch.equal(before.state.token_ids,after.state.token_ids)
    assert torch.equal(before.state.commit_rounds,after.state.commit_rounds)
    assert before.rows[0][:2]==[1,2]
    assert all(t not in (SP.bos,SP.sot,SP.eol,SP.void) for row in before.rows for t in row)
