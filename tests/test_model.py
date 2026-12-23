"""The compact layout conditions each cell on exactly the ideal it faced."""

import torch

from latlm.data import TrainingExample, build_compact_batch, sample_packed_lattice
from latlm.lattice import ProductLatticeState, pack_token_lines
from latlm.model import LatLMConfig, FrontierCoupledTransformer
from latlm.pretraining import sample_trajectory_from_packed


def small_model() -> FrontierCoupledTransformer:
    torch.manual_seed(0)
    model = FrontierCoupledTransformer(LatLMConfig(vocab_size=32, d_model=32, n_heads=4, n_layers=2, d_ff=64))
    model.column_scale = 10
    return model.eval()


def packed():
    return pack_token_lines([[5, 6], [7]], bos_token_id=1, sot_token_id=2, eol_token_id=3, void_token_id=4)


def test_same_round_cells_cannot_attend_to_each_other():
    example = sample_packed_lattice(packed(), num_committed=3, schedule="diagonal")
    batch = build_compact_batch([example], column_scale=10)
    rounds = batch.commit_rounds[0]
    same = rounds[:, None] == rounds[None, :]
    off_diagonal = ~torch.eye(len(rounds), dtype=torch.bool)
    assert not (batch.attention_mask[0] & same & off_diagonal).any()
    # scored cells never see themselves; every cell sees every earlier round
    assert not batch.attention_mask[0].diagonal()[batch.is_query[0]].any()
    earlier = rounds[:, None] > rounds[None, :]
    assert (batch.attention_mask[0] | ~earlier).all()


def test_uncommitted_values_do_not_enter_the_batch():
    first = sample_packed_lattice(packed(), num_committed=3, schedule="diagonal")
    changed = first.targets.clone()
    changed[~first.state.committed] = (changed[~first.state.committed] + 9) % 32
    second = TrainingExample(first.state.clone(), changed)
    a, b = build_compact_batch([first], column_scale=10), build_compact_batch([second], column_scale=10)
    assert not torch.equal(first.targets, second.targets)
    for name in ("kv_tokens", "targets", "features", "attention_mask"):
        torch.testing.assert_close(getattr(a, name), getattr(b, name))


def test_append_only_cache_matches_the_full_forward():
    """A cell's logits in the one-pass layout equal `score_frontier` on the
    state that existed just before its round, through the incremental cache."""

    model = small_model()
    example, _ = sample_trajectory_from_packed(packed(), torch.Generator().manual_seed(0))
    batch = build_compact_batch([example], column_scale=10)
    with torch.no_grad():
        full = model(batch)[0]
    entries = example.state.committed_entries()
    last_round = max(r for _, _, r in entries)
    before = ProductLatticeState.empty(*example.state.shape)
    for r in range(last_round):
        group = [(c, t) for c, t, rr in entries if rr == r]
        before.commit([c for c, _ in group], [t for _, t in group])
    last_cells = [c for c, _, rr in entries if rr == last_round]
    with torch.no_grad():
        scores = model.score_frontier(before, model.build_cache(before), coords=last_cells)
    positions = [i for i, (c, _, rr) in enumerate(entries) if rr == last_round]
    torch.testing.assert_close(full[positions], scores.logits, atol=5e-6, rtol=1e-5)
