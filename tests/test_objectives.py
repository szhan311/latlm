import torch

from latlm.data import build_compact_batch, sample_packed_lattice
from latlm.lattice import pack_token_lines
from latlm.model import LatLMConfig, FrontierCoupledTransformer
from latlm.objectives import LossWeights, latlm_loss
from latlm.pretraining import sample_trajectory_from_packed


def make_model() -> FrontierCoupledTransformer:
    torch.manual_seed(4)
    return FrontierCoupledTransformer(LatLMConfig(vocab_size=16, d_model=32, n_heads=4, n_layers=1, d_ff=64))


def make_packed():
    return pack_token_lines([[5, 6], [7]], bos_token_id=1, sot_token_id=2, eol_token_id=3, void_token_id=4)


def test_loss_ignores_structure_and_balances_line_starts():
    model = make_model()
    example, _ = sample_trajectory_from_packed(make_packed(), torch.Generator().manual_seed(1))
    batch = build_compact_batch([example], column_scale=10)
    logits = model(batch)
    losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), batch.targets, ignore_index=-100, reduction="none")
    content = batch.is_query & batch.content_targets
    boundary = content & batch.coords[..., 1].eq(1)
    rest = content & ~boundary
    assert boundary.any() and rest.any()
    expected = (3 * losses[boundary].sum() + losses[rest].sum()) / (3 * boundary.sum() + rest.sum())
    torch.testing.assert_close(latlm_loss(logits, batch, LossWeights(boundary=3.0)), expected)
    latlm_loss(logits, batch).backward()
    assert torch.isfinite(model.query_embedding.grad).all()


def test_eol_token_id_restores_end_of_line_as_a_supervised_target():
    """Without eol_token_id, content_targets excludes <eol> from the loss --
    the model gets no gradient telling it when a row ends. Passing the id
    adds it back, weighted by LossWeights.eol."""

    model = make_model()
    example, _ = sample_trajectory_from_packed(make_packed(), torch.Generator().manual_seed(1))
    batch = build_compact_batch([example], column_scale=10)
    logits = model(batch)
    eol = batch.is_query & batch.targets.eq(3)
    content = batch.is_query & batch.content_targets
    assert eol.sum() == 2
    losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), batch.targets, ignore_index=-100, reduction="none")
    torch.testing.assert_close(latlm_loss(logits, batch), losses[content].mean())
    expected = (losses[content].sum() + 2 * losses[eol].sum()) / (content.sum() + 2 * eol.sum())
    torch.testing.assert_close(latlm_loss(logits, batch, LossWeights(eol=2.0), eol_token_id=3), expected)
