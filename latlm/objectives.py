from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .data import LatLMBatch


@dataclass(frozen=True)
class LossWeights:
    boundary: float = 1.0  # multiplies the loss of each row's first content token (column 1)
    eol: float = 1.0       # multiplies the loss of <eol> targets


def latlm_loss(
    logits: torch.Tensor,
    batch: LatLMBatch,
    weights: LossWeights = LossWeights(),
    *,
    eol_token_id: int | None = None,
) -> torch.Tensor:
    """Weighted mean token NLL over the scored cells.

    ``content_targets`` marks only real content (`pack_token_lines`), so the
    end-of-line token is excluded by default -- and then the model never
    learns when a row ends (P(eol) ~ 3e-5 at true row ends,
    free-running rows never terminate). Passing `eol_token_id` restores it
    as a supervised target, weighted separately since it is one token in
    every ~20-30.
    """

    target_mask = batch.is_query & batch.valid & batch.targets.ne(-100) & batch.content_targets
    eol_mask = torch.zeros_like(target_mask)
    if eol_token_id is not None:
        eol_mask = batch.is_query & batch.valid & batch.targets.eq(eol_token_id)
        target_mask = target_mask | eol_mask
    token_losses = F.cross_entropy(
        logits.transpose(1, 2), batch.targets, ignore_index=-100, reduction="none"
    )
    token_weights = torch.ones_like(token_losses)
    boundary = batch.coords[..., 1].eq(1) & batch.content_targets & target_mask
    token_weights[boundary] = weights.boundary
    token_weights[eol_mask] = weights.eol
    return (token_losses * token_weights * target_mask).sum() / (
        (token_weights * target_mask).sum().clamp_min(1)
    )
