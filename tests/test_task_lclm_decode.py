import torch

from latlm.ar_baseline import ARConfig, CausalLM
from latlm.lclm_finetune import Cache
from latlm.task_lclm_decode import StaticLCLMCache


def test_native_static_cache_preserves_causal_chunks_and_explicit_positions():
    torch.manual_seed(31)
    model = CausalLM(37, ARConfig(d_model=32, n_layers=2, n_heads=4, d_ff=64)).eval()
    static = StaticLCLMCache(model, 64, 4, graph=False, fused_rope=False)
    # Nonmonotonic rotary positions must not become causal-cache indices.
    chunks = [([1, 8, 9, 2, 11], [0, 1, 2, 256, 257]),
              ([3, 4], [512, 768]), ([5, 6, 7], [513, 769, 1024]),
              ([8], [514]), ([9, 10], [770, 1025])]
    with torch.no_grad():
        for repeat in range(2):
            static.reset()
            reference = Cache(model, 'cpu')
            # Ensure unused cache slots, including leftovers from a request,
            # cannot affect logits.
            for tensor in [*static.K, *static.V]:
                tensor.normal_(mean=12, std=3)
            for tokens, positions in chunks:
                actual = static.forward(tokens, positions)
                expected = reference.forward(tokens, positions)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                n = static.length
                for k, v, rk, rv in zip(static.K, static.V, reference.k, reference.v):
                    torch.testing.assert_close(k[:, :, :n], rk, atol=2e-6, rtol=2e-5)
                    torch.testing.assert_close(v[:, :, :n], rv, atol=2e-6, rtol=2e-5)
