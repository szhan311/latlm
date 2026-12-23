"""Training examples and batches for the compact lattice layout.

A training example is a lattice state (which cells are committed, in which
round) plus the target grid. The compact layout lays every committed cell
out as one sequence position that is both an input and a target: its token
reaches attention only through keys and values, the residual stream carries
only the cell's coordinates, and a cell attends to cells committed in
strictly earlier rounds -- the same conditioning decoding gives it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal, Sequence

import torch

from .lattice import Coordinate, PackedLattice, ProductLatticeState

Schedule = Literal["row", "column", "diagonal", "lclm", "random", "mixed"]


@dataclass(frozen=True)
class TrainingExample:
    state: ProductLatticeState
    targets: torch.Tensor
    content_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "targets", self.targets.to(dtype=torch.long, device="cpu").detach().clone()
        )
        if self.content_mask is not None:
            object.__setattr__(
                self,
                "content_mask",
                self.content_mask.to(dtype=torch.bool, device="cpu").detach().clone(),
            )
        if self.targets.shape != self.state.shape or self.targets.ndim != 2:
            raise ValueError("targets must match the state's two-dimensional shape")
        if (self.targets < 0).any():
            raise ValueError("training targets must contain non-negative token IDs")
        if self.content_mask is not None and self.content_mask.shape != self.targets.shape:
            raise ValueError("content_mask must match targets")
        if self.state.is_complete:
            raise ValueError("a training example must have a non-empty frontier")


@dataclass(frozen=True)
class LatLMBatch:
    coords: torch.Tensor          # (B, L, 2)
    commit_rounds: torch.Tensor   # (B, L) round each cell was committed in
    is_query: torch.Tensor        # (B, L) scored positions (everything but the seed round)
    valid: torch.Tensor           # (B, L) padding mask
    features: torch.Tensor        # (B, L, 8) position features
    attention_mask: torch.Tensor  # (B, L, L) who may attend to whom
    targets: torch.Tensor         # (B, L) token id or -100
    content_targets: torch.Tensor # (B, L) target is real content (not a structural token)
    kv_tokens: torch.Tensor       # (B, L) the cell's own token, seen only through keys/values
    # The row-distance window folded into attention_mask, kept so the fused-
    # kernel predicate (model.build_lattice_block_mask) can apply the same rule.
    row_window: int | None = None

    def to(self, device: torch.device | str) -> LatLMBatch:
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            values[field.name] = value.to(device) if isinstance(value, torch.Tensor) else value
        return LatLMBatch(**values)


def sample_order_ideal(
    targets: torch.Tensor,
    *,
    initial_state: ProductLatticeState | None = None,
    num_committed: int | None = None,
    schedule: Schedule = "mixed",
    generator: torch.Generator | None = None,
    content_mask: torch.Tensor | None = None,
    max_active_rows: int | None = None,
    blocked=None,
) -> TrainingExample:
    """Sample a reachable order ideal without ever exposing future token values.

    ``blocked(state, (row, col)) -> bool`` removes frontier cells a schedule
    may not pick yet -- a task's known dependencies (a row's opening cells
    wait for the row above's end), so the model is never trained to guess
    what it could not know and stays uncertain there at decode time.

    ``max_active_rows`` (rolling rows): row r may start -- commit column 1 --
    only once row r - max_active_rows has reached its end-of-line, so at
    most that many rows are ever in progress. Needs ``content_mask`` to
    know where each row ends. The order-ideal rule is unchanged; this only
    narrows which frontier cells a schedule may pick, exactly as the rolling
    decoder does.
    """

    targets = targets.to(dtype=torch.long, device="cpu")
    if targets.ndim != 2 or (targets < 0).any():
        raise ValueError("targets must be a non-negative two-dimensional tensor")
    if schedule not in {"row", "column", "diagonal", "lclm", "random", "mixed"}:
        raise ValueError(f"unknown schedule: {schedule}")

    state = (
        ProductLatticeState.empty(*targets.shape)
        if initial_state is None
        else initial_state.clone()
    )
    if state.shape != tuple(targets.shape):
        raise ValueError("initial_state and targets must have the same shape")
    initial_count = int(state.committed.sum().item())
    total = targets.numel()
    if initial_count >= total:
        raise ValueError("initial_state must leave at least one frontier target")
    if num_committed is None:
        num_committed = int(
            torch.randint(initial_count, total, (), generator=generator).item()
        )
    if not initial_count <= num_committed < total:
        raise ValueError("num_committed must leave at least one frontier target")

    if max_active_rows is not None:
        if content_mask is None:
            raise ValueError("max_active_rows needs content_mask to know where rows end")
        end_col = 1 + content_mask.to(torch.long).sum(dim=1)  # the <eol> cell of each row

    while int(state.committed.sum().item()) < num_committed:
        frontier = state.frontier()
        if max_active_rows is not None:
            frontier = [
                (r, c) for r, c in frontier
                if c != 1 or r < max_active_rows
                or bool(state.committed[r - max_active_rows, : int(end_col[r - max_active_rows]) + 1].all())
            ]
        if blocked is not None:
            frontier = [cell for cell in frontier if not blocked(state, cell)]
        if not frontier:
            raise RuntimeError("no legal cell outside blocked row starts: the rolling constraint deadlocked")
        active_schedule = schedule
        if schedule == "mixed":
            choices = ("row", "column", "diagonal", "lclm", "random")
            index = int(torch.randint(len(choices), (), generator=generator).item())
            active_schedule = choices[index]

        if active_schedule == "row":
            group = [min(frontier, key=lambda coord: (coord[0], coord[1]))]
        elif active_schedule == "column":
            group = [min(frontier, key=lambda coord: (coord[1], coord[0]))]
        elif active_schedule == "diagonal":
            group = frontier
        elif active_schedule == "lclm":
            # Flatten the fixed waterfall one cell at a time: finish the
            # oldest Manhattan diagonal before using newly unlocked cells.
            group = [min(frontier, key=lambda coord: (sum(coord), coord[0]))]
        else:
            permutation = torch.randperm(len(frontier), generator=generator).tolist()
            width = int(torch.randint(1, len(frontier) + 1, (), generator=generator).item())
            group = [frontier[index] for index in permutation[:width]]

        remaining = num_committed - int(state.committed.sum().item())
        group = group[:remaining]
        values = [int(targets[row, col].item()) for row, col in group]
        state.commit(group, values)

    # Each commit already rejects precedence-illegal cells; audit the finished
    # ideal once instead of re-sweeping the whole lattice on every commit.
    state.validate()
    return TrainingExample(state=state, targets=targets, content_mask=content_mask)


def sample_packed_lattice(packed: PackedLattice, **kwargs) -> TrainingExample:
    kwargs.setdefault("initial_state", packed.initial_state())
    kwargs.setdefault("content_mask", packed.content_mask)
    return sample_order_ideal(packed.targets, **kwargs)


def compact_features(
    rows: int, cols: int, coords: Sequence[Coordinate], column_scale: int | None = None,
    row_scale: int | None = None,
) -> torch.Tensor:
    """Position features: coordinates only, so training and decoding agree by
    construction. Eight entries because trained checkpoints expect eight; the
    last two are always zero.

    ``row_scale``: None divides the row entry by the grid height (the released
    checkpoints; a 12-row decode then shifts every row's feature); 0 drops the absolute row entirely, leaving the rotary row distance
    and the row-0 flag, which is what lets rows roll past the training height;
    a positive integer is a constant divisor.

    ``column_scale`` divides the column entry. The window's own ``cols`` is
    the wrong divisor: `pack_token_lines` sets it from the longest row in the
    window, so a cell's features would summarise rows nobody has written yet
    (tests/test_leakage.py). Pass a global constant -- ``max_line_tokens + 2``,
    a hyperparameter known before decoding. ``None`` keeps the leaky divisor,
    for checkpoints trained before this was found; it is not a valid choice
    for a new run.
    """

    divisor = max(rows - 1, 1) if row_scale is None else row_scale
    col_scale = max((column_scale if column_scale is not None else cols) - 1, 1)
    return torch.tensor(
        [
            [1.0, 0.0 if divisor == 0 else row / divisor, col / col_scale,
             float(row == 0), float(col == 0), float(row > 0 and col > 0), 0.0, 0.0]
            for row, col in coords
        ],
        dtype=torch.float32,
    )


def build_compact_batch(
    examples: Sequence[TrainingExample],
    *,
    row_window: int | None = None,
    column_scale: int | None = None,
    drop_void: int | None = None,
    row_scale: int | None = None,
) -> LatLMBatch:
    """One position per committed cell, each both an input and a target.

    ``drop_void``: the void token id, or None. When given, void cells -- the
    filler a row needs after its <eol> so the rows below can advance -- are
    left out of the sequence entirely: they stay committed in the lattice
    state (that is what keeps the order-ideal rule legal) but get no
    position, no key/value and no query. They carry nothing the <eol> did
    not already say, and on the sentence corpus they are 41% of the valid
    positions.
    """

    batch_size = len(examples)
    entries = [
        [e for e in example.state.committed_entries()
         if drop_void is None or int(e[1]) != drop_void]
        for example in examples
    ]
    max_length = max(len(e) for e in entries)

    kv_tokens = torch.zeros((batch_size, max_length), dtype=torch.long)
    coords = torch.zeros((batch_size, max_length, 2), dtype=torch.long)
    commit_rounds = torch.full((batch_size, max_length), -1, dtype=torch.long)
    is_query = torch.zeros((batch_size, max_length), dtype=torch.bool)
    valid = torch.zeros((batch_size, max_length), dtype=torch.bool)
    features = torch.zeros((batch_size, max_length, 8), dtype=torch.float32)
    targets = torch.full((batch_size, max_length), -100, dtype=torch.long)
    content_targets = torch.zeros((batch_size, max_length), dtype=torch.bool)

    for index, (example, committed) in enumerate(zip(examples, entries, strict=True)):
        state = example.state
        length = len(committed)
        cell_coords = [coord for coord, _, _ in committed]
        rounds = [round_index for _, _, round_index in committed]
        valid[index, :length] = True
        kv_tokens[index, :length] = torch.tensor([tok for _, tok, _ in committed])
        coords[index, :length] = torch.tensor(cell_coords)
        commit_rounds[index, :length] = torch.tensor(rounds)
        features[index, :length] = compact_features(state.rows, state.cols, cell_coords, column_scale, row_scale)
        first_round = min(rounds)
        for offset, ((row, col), token, round_index) in enumerate(committed):
            # Cells from the seed state have nothing earlier to condition on;
            # they stay inputs so every supervised row has a non-empty mask.
            if round_index == first_round:
                continue
            is_query[index, offset] = True
            targets[index, offset] = int(token)
            content_targets[index, offset] = (
                True if example.content_mask is None else bool(example.content_mask[row, col])
            )

    attention_mask = _make_compact_mask(valid, is_query, commit_rounds)
    if row_window is not None:
        # The row axis uses rotary encoding, so attention depends on the row
        # *distance*, not the row index. Keeping every cell within a window of
        # `row_window` rows holds that distance inside the range the model was
        # trained on, which is what lets a grid trained W rows tall decode a
        # document of any length: W is a parallelism width, not a line limit.
        rows = coords[..., 0]
        distance = rows[:, :, None] - rows[:, None, :]
        attention_mask = attention_mask & (distance >= 0) & (distance < row_window)
        identity = torch.eye(max_length, dtype=torch.bool)[None]
        attention_mask = attention_mask | (identity & ~is_query[:, :, None] & valid[:, :, None])
    return LatLMBatch(
        coords=coords, commit_rounds=commit_rounds, is_query=is_query, valid=valid,
        features=features, attention_mask=attention_mask, targets=targets,
        content_targets=content_targets, kv_tokens=kv_tokens, row_window=row_window,
    )


def _make_compact_mask(
    valid: torch.Tensor, is_query: torch.Tensor, rounds: torch.Tensor
) -> torch.Tensor:
    """Strictly earlier rounds only; no diagonal, so no cell sees its own token."""

    batch_size, length = valid.shape
    earlier = rounds[:, :, None] > rounds[:, None, :]
    mask = earlier & valid[:, None, :] & valid[:, :, None]
    # Input-only positions are never scored, so letting them see themselves
    # keeps their attention row non-empty without leaking a target.
    identity = torch.eye(length, dtype=torch.bool, device=valid.device)[None]
    return mask | (identity & ~is_query[:, :, None])
