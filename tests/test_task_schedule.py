import random

import pytest
import torch

from latlm.lattice import ProductLatticeState
from latlm.task_schedule import TaskSchedule


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (4, 8), (13, 32)])
@pytest.mark.parametrize("seed", [0, 7, 31])
def test_incremental_frontier_matches_every_reference_commit(shape, seed):
    reference = ProductLatticeState.empty(*shape)
    incremental = TaskSchedule(reference)
    rng = random.Random(seed)
    while not reference.is_complete:
        frontier = reference.frontier()
        assert incremental.frontier() == frontier
        chosen = rng.sample(frontier, rng.randint(1, len(frontier)))
        tokens = [rng.randrange(64) for _ in chosen]
        assert incremental.commit(chosen, tokens) == reference.commit(chosen, tokens)
        actual = incremental.materialize()
        for field in ("token_ids", "committed", "commit_rounds", "legal_since"):
            assert torch.equal(getattr(actual, field), getattr(reference, field))
        assert incremental.next_round == reference.next_round
        # Reinitialization from any reachable nonempty prefix is also exact.
        resumed = TaskSchedule(actual)
        assert resumed.frontier() == incremental.frontier()
    assert incremental.frontier() == []


@pytest.mark.parametrize("coords,tokens,error", [([], [], ValueError),
    ([(0, 0), (0, 0)], [1, 2], ValueError), ([(0, 1)], [3], ValueError),
    ([(2, 0)], [1], IndexError), ([(0, 0)], [-1], ValueError)])
def test_incremental_frontier_rejects_invalid_commits(coords, tokens, error):
    state = TaskSchedule(ProductLatticeState.empty(2, 2))
    with pytest.raises(error):
        state.commit(coords, tokens)
