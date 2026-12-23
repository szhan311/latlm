import pytest
import torch

from latlm.data import sample_order_ideal
from latlm.lattice import ProductLatticeState, pack_token_lines


def test_eager_frontier_is_an_antichain_and_reaches_depth_bound():
    rows, cols = 3, 4
    state = ProductLatticeState.empty(rows, cols)
    targets = torch.arange(1, rows * cols + 1).view(rows, cols)
    rounds = 0
    while not state.is_complete:
        frontier = state.frontier()
        for index, (row, col) in enumerate(frontier):
            for other_row, other_col in frontier[index + 1 :]:
                assert not (row <= other_row and col <= other_col)
                assert not (other_row <= row and other_col <= col)
        state.commit(frontier, [targets[coord].item() for coord in frontier])
        rounds += 1
        state.validate()

    assert rounds == rows + cols - 1
    expected_rounds = torch.tensor(
        [[row + col for col in range(cols)] for row in range(rows)]
    )
    torch.testing.assert_close(state.commit_rounds, expected_rounds)


def test_illegal_commit_is_rejected_without_mutation():
    state = ProductLatticeState.empty(2, 2)
    with pytest.raises(ValueError, match="not precedence-legal"):
        state.commit([(1, 1)], [7])
    assert state.frontier() == [(0, 0)]
    assert not state.committed.any()


def test_line_packing_is_reversible_and_seeds_two_axis_frontier():
    packed = pack_token_lines(
        [[10, 11], [12]],
        bos_token_id=1,
        sot_token_id=2,
        eol_token_id=3,
        void_token_id=4,
    )
    assert packed.targets.tolist() == [[1, 10, 11, 3], [2, 12, 3, 4]]
    assert packed.unpack_lines() == [[10, 11], [12]]
    assert packed.initial_state().frontier() == [(0, 1), (1, 0)]


@pytest.mark.parametrize(
    "schedule", ["row", "column", "diagonal", "lclm", "random", "mixed"]
)
def test_all_training_schedules_produce_reachable_order_ideals(schedule):
    targets = torch.arange(1, 13).view(3, 4)
    example = sample_order_ideal(
        targets,
        num_committed=7,
        schedule=schedule,
        generator=torch.Generator().manual_seed(3),
    )
    assert int(example.state.committed.sum()) == 7
    assert example.state.frontier()
    example.state.validate()


def test_lclm_schedule_flattens_each_waterfall_diagonal():
    targets = torch.arange(1, 13).view(3, 4)
    example = sample_order_ideal(targets, num_committed=6, schedule="lclm")
    coords = [coord for coord, _, _ in example.state.committed_entries()]
    assert coords == [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]
