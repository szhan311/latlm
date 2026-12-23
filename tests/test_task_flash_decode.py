import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("flash_attn")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashAttention requires CUDA")


@pytest.mark.parametrize("row_window", [None, 1, 3])
def test_packed_flash_preserves_irregular_visibility_and_empty_rows(row_window):
    from latlm.task_flash_decode import packed_flash_attention, row_visibility_plan
    torch.manual_seed(41)
    q = torch.randn(1, 2, 5, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 19, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    rows = torch.tensor([4, 0, 3, 1, 5, 2, 0, 1, 2, 3, 4, 5, 0, 3, 4, 1, 2, 1, 5], device="cuda")
    query_rows = torch.tensor([7, 2, 2, 4, 0], device="cuda")
    real = torch.tensor([True, True, True, True, False], device="cuda")
    valid = torch.rand(19, device="cuda") > .5
    new = (~valid) & (torch.rand(19, device="cuda") > .5)
    commits = 2
    mask = torch.cat((valid[None].expand(commits, -1), (valid | new)[None].expand(5 - commits, -1)))
    if row_window is not None:
        distance = query_rows[:, None] - rows[None]
        mask &= ((distance >= 0) & (distance < row_window)) | ~real[:, None]
    plan = row_visibility_plan(valid, new, rows, query_rows, real, commits, row_window)
    actual = packed_flash_attention(q, k, v, *plan)
    expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask[None, None])
    torch.testing.assert_close(actual.float(), expected, atol=.02, rtol=.02)
    if row_window == 1:
        assert torch.equal(actual[:, :, 0], torch.zeros_like(actual[:, :, 0]))
    # A forbidden future value must never affect this query, even if extreme.
    before = packed_flash_attention(q, k, v, *plan)
    k[:, :, ~mask[1]] = 1000
    v[:, :, ~mask[1]] = -1000
    after = packed_flash_attention(q, k, v, *plan)
    torch.testing.assert_close(before[:, :, 1], after[:, :, 1], rtol=0, atol=0)


@pytest.mark.parametrize("policy,threshold", [("raster", float("inf")), ("fixed", float("inf")),
                                              ("defer", 0.), ("defer", 4.)])
def test_flash_task_graph_matches_eager_and_reference_logits(policy, threshold):
    from latlm.lattice import pack_token_lines
    from latlm.model import LatLMConfig, FrontierCoupledTransformer
    from latlm.pretraining import StructuralTokens
    from latlm.task_flash_decode import TaskFlashLatticeDecoder
    torch.manual_seed(17)
    specials = StructuralTokens(bos=60, sot=61, eol=62, void=63)
    model = FrontierCoupledTransformer(LatLMConfig(vocab_size=64, d_model=128,
        n_heads=2, n_layers=2, d_ff=256)).cuda().bfloat16().eval()
    model.void_token_id, model.row_window = specials.void, 3
    packed = pack_token_lines([[3, 4], [], [5, 6, 7], [8]], bos_token_id=60,
        sot_token_id=61, eol_token_id=62, void_token_id=63)
    packed.content_mask[:2] = False
    eager, graph = [TaskFlashLatticeDecoder(model, specials, graph=x) for x in (False, True)]
    eager.prepare(packed); graph.prepare(packed)
    differences = []

    def observer(state, frontier, logits, chosen):
        reference = model.score_frontier(state, coords=frontier).logits.float()
        keep = [i for i in range(64) if i not in (60, 61, 63)]
        differences.append(float((logits[:, keep] - reference[:, keep]).abs().max()))

    kwargs = dict(policy=policy, width=2, threshold=threshold)
    a, sa = eager.decode(packed, 2, **kwargs, observer=observer if policy != "raster" else None)
    for _ in range(2):
        b, sb = graph.decode(packed, 2, **kwargs)
        assert torch.equal(a.token_ids, b.token_ids)
        assert torch.equal(a.commit_rounds, b.commit_rounds)
        assert sa == sb
    if differences:
        assert max(differences) < .025
    if policy == "raster" or threshold == 0:
        assert sa["cells"] == sa["rounds"]


def test_flash_ar_graph_matches_eager():
    from latlm.ar_baseline import ARConfig, CausalLM
    from latlm.pretraining import StructuralTokens
    from latlm.task_flash_decode import TaskFlashARDecoder
    torch.manual_seed(17)
    model = CausalLM(64, ARConfig(d_model=128, n_heads=2, n_layers=2, d_ff=256)).cuda().bfloat16().eval()
    specials = StructuralTokens(bos=60, sot=61, eol=62, void=63)
    eager, graph = [TaskFlashARDecoder(model, specials, graph=x) for x in (False, True)]
    eager.prepare(32); graph.prepare(32)
    expected = eager.decode([60, 61, 4, 5, 62], 2, 12, capacity=32)
    assert graph.decode([60, 61, 4, 5, 62], 2, 12, capacity=32) == expected
    assert graph.decode([60, 61, 4, 5, 62], 2, 12, capacity=32) == expected
