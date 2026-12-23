"""Sharing unchanged rotary tables must preserve causal logits and caches."""
import pytest
import torch

from latlm.ar_baseline import ARConfig, CausalLM
from latlm.graph_decode import StaticCausalDecoder
from latlm.task_lclm_decode import StaticLCLMCache


@pytest.mark.parametrize('device,graph', [('cpu', False), ('cuda', False), ('cuda', True)])
def test_ar_shared_rotary_is_bit_exact_through_reset(device, graph):
    if device=='cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    torch.manual_seed(31)
    model=CausalLM(37,ARConfig(d_model=32,n_layers=3,n_heads=4,d_ff=64)).to(device).eval()
    a=StaticCausalDecoder(model,64,fused_rope=device=='cuda')
    b=StaticCausalDecoder(model,64,fused_rope=device=='cuda',shared_rope=True)
    if graph:a.capture();b.capture()
    with torch.no_grad():
        for prompt in [[1,3,5,7],[1,4,6],[1,3,5,7]]:
            values=torch.tensor([prompt],device=device)
            assert torch.equal(a.prefill(values),b.prefill(values))
            for token in [8,9,4,2,7]:
                assert torch.equal(a.step(token),b.step(token))
            n=int(a.pos)
            assert n==int(b.pos)
            for x,y in zip(a.K+a.V,b.K+b.V):assert torch.equal(x[:,:,:n],y[:,:,:n])


@pytest.mark.parametrize('device,graph', [('cpu', False), ('cuda', False), ('cuda', True)])
def test_native_shared_rotary_keeps_explicit_positions_and_history(device, graph):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.manual_seed(31)
    model=CausalLM(37,ARConfig(d_model=32,n_layers=3,n_heads=4,d_ff=64)).to(device).eval()
    a=StaticLCLMCache(model,64,4,graph=graph,fused_rope=device=='cuda')
    b=StaticLCLMCache(model,64,4,graph=graph,fused_rope=device=='cuda',shared_rope=True)
    chunks=[([1,8,9,2,11],[0,1,2,256,257]),([3,4],[512,768]),
            ([5,6,7],[513,769,1024]),([8],[514]),([9,10],[770,1025])]
    with torch.no_grad():
        for _ in range(2):
            a.reset();b.reset()
            for tokens,positions in chunks:
                assert torch.equal(a.forward(tokens,positions),b.forward(tokens,positions))
                assert a.history==b.history and a.length==b.length
                for x,y in zip(a.K+a.V,b.K+b.V):
                    assert torch.equal(x[:,:,:a.length],y[:,:,:a.length])
