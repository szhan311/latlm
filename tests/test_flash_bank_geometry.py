"""Bound stored K/V without changing FlashAttention's reduction geometry."""
import pytest
import torch

pytest.importorskip("flash_attn")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('banks', [2, 7])
@pytest.mark.parametrize('length,capacity', [(37,128), (768,1350)])
def test_fused_gather_respects_padded_bank_stride(banks,length,capacity):
    from latlm.fused_kv import gather_kv_banks
    torch.manual_seed(81)
    k=torch.randn(1,2,length,64,device='cuda',dtype=torch.bfloat16)
    v=torch.randn_like(k)
    order=torch.stack([torch.randperm(length,device='cuda') for _ in range(banks)])
    keys,values=gather_kv_banks(k,v,order,capacity=capacity)
    assert keys.shape==(banks,capacity,2,64)
    assert torch.equal(keys[:,:length],k[0].transpose(0,1)[order])
    assert torch.equal(values[:,:length],v[0].transpose(0,1)[order])


@pytest.mark.parametrize('fused', [False,True])
@pytest.mark.parametrize('valid_count', [37,125,256])
@pytest.mark.parametrize('query_count', [6,12])
def test_bounded_attention_matches_original_bank_geometry(fused,valid_count,query_count):
    from latlm.task_flash_decode import row_visibility_plan,packed_flash_attention
    torch.manual_seed(81)
    capacity,length,heads,dim=1350,768,16,64
    q=torch.randn(1,heads,query_count,dim,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(1,heads,capacity,dim,device='cuda',dtype=torch.bfloat16)
    v=torch.randn_like(k)
    valid=torch.arange(capacity,device='cuda')<valid_count
    new=(torch.arange(capacity,device='cuda')>=valid_count)&(torch.arange(capacity,device='cuda')<valid_count+5)
    rows=torch.arange(capacity,device='cuda')%9
    query_rows=torch.arange(query_count,device='cuda')%9
    real=torch.ones(query_count,device='cuda',dtype=torch.bool)
    plan=row_visibility_plan(valid,new,rows,query_rows,real,query_count//2,3)
    expected=packed_flash_attention(q,k,v,*plan,fused_gather=fused)
    plan2=row_visibility_plan(valid[:length],new[:length],rows[:length],query_rows,real,query_count//2,3)
    actual=packed_flash_attention(q,k[:,:,:length],v[:,:,:length],*plan2,fused_gather=fused,bank_capacity=capacity)
    assert torch.equal(expected,actual)


def test_padding_is_not_read_by_flash_attention():
    from flash_attn import flash_attn_with_kvcache
    torch.manual_seed(81)
    q=torch.randn(12,1,16,64,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(2,1350,16,64,device='cuda',dtype=torch.bfloat16)
    v=torch.randn_like(k)
    ends=torch.full((12,),123,device='cuda',dtype=torch.int32)
    batch=torch.arange(12,device='cuda',dtype=torch.int32)%2
    a=flash_attn_with_kvcache(q,k,v,cache_seqlens=ends,cache_batch_idx=batch,causal=False)
    k[:,768:]=float('nan');v[:,768:]=float('nan')
    b=flash_attn_with_kvcache(q,k,v,cache_seqlens=ends,cache_batch_idx=batch,causal=False)
    assert torch.equal(a,b)
