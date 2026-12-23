"""Incremental host bookkeeping for free-running rectangular task decoding."""
from __future__ import annotations

import torch

from .lattice import ProductLatticeState


class TaskSchedule:
    """Keep each row's committed prefix length instead of rescanning tensors.

    Commit batches and virtual padding rounds retain their original ordering.
    A full ProductLatticeState is reconstructed at the request boundary.
    """

    def __init__(self, state: ProductLatticeState):
        self.rows, self.cols = state.shape
        self.lengths = state.committed.sum(-1).tolist()
        self.tokens = state.token_ids.tolist()
        self.rounds = state.commit_rounds.tolist()
        self.legal_since = state.legal_since.tolist()
        self.next_round = state.next_round

    def frontier(self):
        return [(r, c) for r, c in enumerate(self.lengths)
                if c < self.cols and (r == 0 or self.lengths[r - 1] > c)]

    def commit(self, coords, token_ids):
        coords, values = list(coords), [int(t) for t in token_ids]
        if not coords or len(coords) != len(values) or len(set(coords)) != len(coords):
            raise ValueError("require a nonempty set of distinct cells and matching tokens")
        frontier = set(self.frontier())
        for r, c in coords:
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise IndexError((r, c))
            if (r, c) not in frontier:
                raise ValueError("cell is not precedence-legal")
        if any(t < 0 for t in values):
            raise ValueError("committed token IDs must be non-negative")
        round_index = self.next_round
        for (r, c), token in zip(coords, values):
            self.tokens[r][c] = token
            self.rounds[r][c] = round_index
            self.legal_since[r][c] = -1
            self.lengths[r] += 1
        self.next_round += 1
        for r, c in self.frontier():
            if self.legal_since[r][c] < 0:
                self.legal_since[r][c] = self.next_round
        return round_index

    def materialize(self):
        return ProductLatticeState(
            torch.tensor(self.tokens, dtype=torch.long),
            torch.arange(self.cols)[None] < torch.tensor(self.lengths)[:, None],
            torch.tensor(self.rounds, dtype=torch.long),
            torch.tensor(self.legal_since, dtype=torch.long))
