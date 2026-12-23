"""The LCLM layout port reproduces the reference layout of
github.com/duoduoyeah/lclm (multithread_layout.compile_doc_v4 /
compute_targets_v4) on its own test document."""

from latlm.lclm_layout import compile_doc, pack_rows
import pytest
import torch

BOS, SOT, EOT, SOT_TAIL = 1, 2, 3, 5


def test_uncapped_waterfall_matches_reference():
    lines = [[100], [200, 201, 202, 203], [210, 211, 212], [220, 221], [300, 301]]
    lay = compile_doc(lines, bos=BOS, sot=SOT, sot_tail=SOT_TAIL, eot=EOT, stride=256, warmup_threshold=0)
    assert lay.tokens == [BOS, 100,
                          SOT, 200, SOT, 201, 210, SOT, 202, 211, 220, SOT, 203, 212, 221,
                          SOT_TAIL, 300, 301]
    assert lay.thread == [0, 0, 1, 1, 2, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 4, 4]
    assert lay.rope_idx == [0, 1,
                            256, 257, 512, 258, 513, 768, 259, 514, 769, 1024, 260, 515, 770,
                            1025, 1026, 1027]
    assert lay.targets == [100, EOT,
                           200, 201, 210, 202, 211, 220, 203, 212, 221, SOT_TAIL, EOT, EOT, EOT,
                           300, 301, BOS]


def test_warmup_threshold_takes_lines_until_content_exceeds_it():
    lines = [[1] * 10, [2] * 10, [3] * 10, [4] * 3, [5] * 2]
    lay = compile_doc(lines, bos=BOS, sot=SOT, sot_tail=SOT_TAIL, eot=EOT, warmup_threshold=16)
    # 10 + 10 > 16 -> two warmup lines, sequential (no waterfall interleaving)
    assert lay.tokens[:23] == [BOS] + [1] * 10 + [SOT] + [2] * 10 + [SOT]
    assert lay.thread[:22] == [0] * 11 + [1] * 11


def test_one_line_document_is_a_plain_causal_row():
    lay = compile_doc([[7, 8, 9]], bos=BOS, sot=SOT, sot_tail=SOT_TAIL, eot=EOT)
    assert lay.tokens == [BOS, 7, 8, 9] and lay.targets == [7, 8, 9, BOS] and lay.rope_idx == [0, 1, 2, 3]


def test_pack_rows_offsets_rope_to_stride_multiples():
    a = compile_doc([[1, 2], [3, 4]], bos=BOS, sot=SOT, sot_tail=SOT_TAIL, eot=EOT)
    tokens, targets, rope, used = pack_rows([a, a, a], context=16)
    assert used == 2 and len(tokens) == len(targets) == len(rope) == 16
    # second copy starts at the next multiple of 256 above the first copy's max index (259)
    assert rope[len(a.tokens)] == 512 and targets[-1] == -1


@pytest.mark.parametrize("middle", [[], [[]], [[20]], [[20, 21], []],
                                    [[], []], [[20, 21, 22, 23], [30, 31, 32]]])
def test_generation_matches_training_layout_and_logits(monkeypatch, middle):
    from latlm import lclm_finetune as ft
    from latlm.ar_baseline import ARConfig, CausalLM
    from latlm.lclm_layout import compile_groups
    from latlm.pretraining import StructuralTokens

    specials = StructuralTokens(BOS, SOT, EOT, SOT_TAIL)
    layout = compile_groups([[10]], middle, [40, 41], bos=BOS, sot=SOT,
                            eot=EOT, sot_tail=SOT_TAIL)
    target = dict(zip(layout.rope_idx, layout.targets))
    calls = []

    class ForcedCache:
        def __init__(self, *args):
            pass

        def forward(self, tokens, positions):
            calls.append((tokens, positions))
            logits = torch.full((len(tokens), 64), -100.)
            for i, p in enumerate(positions):
                logits[i, target[p]] = 100.
            return logits

    actual_cache = ft.Cache
    monkeypatch.setattr(ft, "Cache", ForcedCache)
    rows, tail, rounds = ft.generate(None, [[10]], len(middle), specials,
                                    torch.device("cpu"), 16)
    assert rows == middle and tail == [40, 41]
    assert rounds == len(calls) - 1  # exclude prompt prefill
    assert [(t, p) for ts, ps in calls for t, p in zip(ts, ps)] == list(zip(layout.tokens, layout.rope_idx))
    torch.manual_seed(7)
    model = CausalLM(64, ARConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64)).eval()
    with torch.no_grad():
        full = model(torch.tensor([layout.tokens]), torch.tensor([layout.rope_idx]))[0]
        cache = actual_cache(model, torch.device("cpu"))
        replay = torch.cat([cache.forward(ts, ps) for ts, ps in calls])
    torch.testing.assert_close(full, replay, atol=2e-6, rtol=1e-5)
