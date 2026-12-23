from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

Coordinate = tuple[int, int]


class ProductLatticeState:
    """Monotonic state for a rectangular left-AND-upper product order.

    State tensors deliberately contain committed values only. Ground-truth values
    for uncommitted cells belong in a separate training example.
    """

    def __init__(
        self,
        token_ids: torch.Tensor,
        committed: torch.Tensor,
        commit_rounds: torch.Tensor,
        legal_since: torch.Tensor,
    ) -> None:
        self.token_ids = token_ids.to(dtype=torch.long, device="cpu").detach().clone()
        self.committed = committed.to(dtype=torch.bool, device="cpu").detach().clone()
        self.commit_rounds = commit_rounds.to(dtype=torch.long, device="cpu").detach().clone()
        self.legal_since = legal_since.to(dtype=torch.long, device="cpu").detach().clone()
        self.validate()

    @classmethod
    def empty(cls, rows: int, cols: int) -> ProductLatticeState:
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be positive")
        shape = (rows, cols)
        legal_since = torch.full(shape, -1)
        legal_since[0, 0] = 0
        return cls(
            token_ids=torch.full(shape, -1),
            committed=torch.zeros(shape, dtype=torch.bool),
            commit_rounds=torch.full(shape, -1),
            legal_since=legal_since,
        )

    @property
    def rows(self) -> int:
        return self.token_ids.shape[0]

    @property
    def cols(self) -> int:
        return self.token_ids.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.cols

    @property
    def next_round(self) -> int:
        if not self.committed.any():
            return 0
        return int(self.commit_rounds[self.committed].max().item()) + 1

    @property
    def is_complete(self) -> bool:
        return bool(self.committed.all())

    def clone(self) -> ProductLatticeState:
        return ProductLatticeState(
            self.token_ids.clone(),
            self.committed.clone(),
            self.commit_rounds.clone(),
            self.legal_since.clone(),
        )

    def frontier_mask(self) -> torch.Tensor:
        left_ready = torch.ones_like(self.committed)
        left_ready[:, 1:] = self.committed[:, :-1]
        upper_ready = torch.ones_like(self.committed)
        upper_ready[1:, :] = self.committed[:-1, :]
        return ~self.committed & left_ready & upper_ready

    def frontier(self) -> list[Coordinate]:
        return [tuple(map(int, coord)) for coord in self.frontier_mask().nonzero().tolist()]

    def wait_age(self, coord: Coordinate) -> int:
        row, col = coord
        if not self.frontier_mask()[row, col]:
            raise ValueError(f"{coord} is not on the current frontier")
        return self.next_round - int(self.legal_since[row, col].item())

    def commit(self, coords: Iterable[Coordinate], token_ids: Iterable[int]) -> int:
        coords = list(coords)
        values = [int(token) for token in token_ids]
        if not coords:
            raise ValueError("a commit set must be non-empty")
        if len(coords) != len(values):
            raise ValueError("coords and token_ids must have the same length")
        if len(set(coords)) != len(coords):
            raise ValueError("a commit set cannot contain duplicate cells")

        frontier = self.frontier_mask()
        for row, col in coords:
            if not (0 <= row < self.rows and 0 <= col < self.cols):
                raise IndexError(f"cell {(row, col)} is outside lattice {self.shape}")
            if not frontier[row, col]:
                raise ValueError(f"cell {(row, col)} is not precedence-legal")

        round_index = self.next_round
        for (row, col), token in zip(coords, values, strict=True):
            if token < 0:
                raise ValueError("committed token IDs must be non-negative")
            self.token_ids[row, col] = token
            self.committed[row, col] = True
            self.commit_rounds[row, col] = round_index
            self.legal_since[row, col] = -1

        self._refresh_legal_since()
        return round_index

    def committed_entries(self) -> list[tuple[Coordinate, int, int]]:
        entries: list[tuple[Coordinate, int, int]] = []
        for row, col in self.committed.nonzero().tolist():
            entries.append(
                (
                    (int(row), int(col)),
                    int(self.token_ids[row, col].item()),
                    int(self.commit_rounds[row, col].item()),
                )
            )
        return sorted(entries, key=lambda item: (item[2], item[0][0], item[0][1]))

    def _refresh_legal_since(self) -> None:
        frontier = self.frontier_mask()
        newly_legal = frontier & self.legal_since.lt(0)
        self.legal_since[newly_legal] = self.next_round

    def validate(self) -> None:
        expected_shape = self.token_ids.shape
        if self.token_ids.ndim != 2 or any(
            tensor.shape != expected_shape
            for tensor in (self.committed, self.commit_rounds, self.legal_since)
        ):
            raise ValueError("all state tensors must share a two-dimensional shape")
        if (self.token_ids[self.committed] < 0).any():
            raise ValueError("every committed cell must contain a token")
        if (self.token_ids[~self.committed] != -1).any():
            raise ValueError("uncommitted token values must remain absent")
        if (self.commit_rounds[self.committed] < 0).any():
            raise ValueError("every committed cell must have a commit round")
        if (self.commit_rounds[~self.committed] != -1).any():
            raise ValueError("uncommitted cells cannot have a commit round")

        if self.cols > 1:
            children = self.committed[:, 1:]
            if (children & ~self.committed[:, :-1]).any():
                raise ValueError("committed region is not downward closed on rows")
            if (
                children
                & self.commit_rounds[:, :-1].ge(self.commit_rounds[:, 1:])
            ).any():
                raise ValueError("left predecessors must commit in an earlier round")
        if self.rows > 1:
            children = self.committed[1:, :]
            if (children & ~self.committed[:-1, :]).any():
                raise ValueError("committed region is not downward closed on columns")
            if (
                children
                & self.commit_rounds[:-1, :].ge(self.commit_rounds[1:, :])
            ).any():
                raise ValueError("upper predecessors must commit in an earlier round")

        frontier = self.frontier_mask()
        if (self.legal_since[frontier] < 0).any():
            raise ValueError("every frontier cell must record when it became legal")
        if (self.legal_since[~frontier] != -1).any():
            raise ValueError("only current frontier cells may have a legal-since round")


@dataclass(frozen=True)
class PackedLattice:
    targets: torch.Tensor
    content_mask: torch.Tensor
    bos_token_id: int
    sot_token_id: int
    eol_token_id: int
    void_token_id: int

    def initial_state(self) -> ProductLatticeState:
        state = ProductLatticeState.empty(*self.targets.shape)
        state.commit([(0, 0)], [self.bos_token_id])
        return state

    def unpack_lines(self, generated: torch.Tensor | None = None) -> list[list[int]]:
        grid = self.targets if generated is None else generated
        if grid.shape != self.targets.shape:
            raise ValueError("generated grid does not match the packed lattice shape")
        lines: list[list[int]] = []
        for row in grid.tolist():
            content: list[int] = []
            for token in row[1:]:
                if token in (self.eol_token_id, self.void_token_id):
                    break
                content.append(int(token))
            lines.append(content)
        return lines


def pack_token_lines(
    lines: Sequence[Sequence[int]],
    *,
    bos_token_id: int,
    sot_token_id: int,
    eol_token_id: int,
    void_token_id: int,
) -> PackedLattice:
    """Pack tokenized lines as ``anchor + content + EOL + VOID`` rows."""

    if not lines:
        raise ValueError("at least one line is required")
    special_ids = (bos_token_id, sot_token_id, eol_token_id, void_token_id)
    if any(token < 0 for token in special_ids) or len(set(special_ids)) != 4:
        raise ValueError("special token IDs must be distinct and non-negative")
    if any(int(token) < 0 for line in lines for token in line):
        raise ValueError("content token IDs must be non-negative")

    width = max(len(line) for line in lines) + 2
    targets = torch.full((len(lines), width), void_token_id, dtype=torch.long)
    content_mask = torch.zeros_like(targets, dtype=torch.bool)
    for row, line in enumerate(lines):
        targets[row, 0] = bos_token_id if row == 0 else sot_token_id
        if line:
            end = 1 + len(line)
            targets[row, 1:end] = torch.tensor(line, dtype=torch.long)
            content_mask[row, 1:end] = True
        targets[row, 1 + len(line)] = eol_token_id

    return PackedLattice(
        targets=targets,
        content_mask=content_mask,
        bos_token_id=bos_token_id,
        sot_token_id=sot_token_id,
        eol_token_id=eol_token_id,
        void_token_id=void_token_id,
    )
