import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused rotation requires CUDA")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("shape", [(1, 2, 1, 64), (1, 8, 8, 96), (1, 8, 26, 96),
                                  (1, 16, 1, 80), (1, 16, 12, 80)])
def test_fused_rope_preserves_every_float32_multiply_add(dtype, interleaved, shape):
    from latlm.fused_rope import fused_rotate
    torch.manual_seed(23)
    _, heads, n, dim = shape
    # Match the noncontiguous Q/K view coming from the packed QKV projection.
    source = torch.randn(1, n, heads * dim * 3, device="cuda", dtype=dtype)
    t = source[..., :heads * dim].reshape(1, n, heads, dim).transpose(1, 2)
    angles = torch.randn(1, 1, n + 3, dim // 2, device="cuda")
    cos, sin = angles.cos()[:, :, :n], angles.sin()[:, :, :n]
    if interleaved:
        a, b = t[..., 0::2], t[..., 1::2]
        expected = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)
    else:
        a, b = t.chunk(2, -1)
        expected = torch.cat((a * cos - b * sin, a * sin + b * cos), -1)
    actual = fused_rotate(t, cos, sin, interleaved=interleaved)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused_rotate(t, cos, sin, interleaved=interleaved)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)
