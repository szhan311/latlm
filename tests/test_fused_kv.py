import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused K/V gather requires CUDA")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("length,heads,dim", [(19, 2, 64), (392, 8, 96), (402, 16, 80)])
def test_fused_kv_gather_preserves_reordered_and_duplicated_values(dtype, length, heads, dim):
    from latlm.fused_kv import gather_kv_banks
    torch.manual_seed(67)
    k = torch.randn(1, heads, length, dim * 2, device="cuda", dtype=dtype)[..., ::2]
    v = torch.randn(1, length, heads, dim, device="cuda", dtype=dtype).transpose(1, 2)
    order = torch.randint(length, (2, length), device="cuda")
    expected = k[0].transpose(0, 1)[order], v[0].transpose(0, 1)[order]
    actual = gather_kv_banks(k, v, order)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = gather_kv_banks(k, v, order)
    graph.replay()
    for a, b in zip(captured, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
