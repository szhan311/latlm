"""Structural tokens and example sampling for pretraining."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .data import Schedule, TrainingExample, sample_packed_lattice

STAGE1_SCHEDULES: tuple[Schedule, ...] = ("row", "column", "diagonal", "random", "lclm")


@dataclass(frozen=True)
class StructuralTokens:
    bos: int
    sot: int
    eol: int
    void: int

    @classmethod
    def from_tokenizer(cls, tokenizer) -> StructuralTokens:
        values = (
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "sep_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
        )
        if any(value is None for value in values) or len(set(values)) != 4:
            raise ValueError("the tokenizer needs distinct BOS, SEP/SOT, EOS/EOL, and PAD/VOID IDs")
        return cls(*(int(value) for value in values))


@dataclass(frozen=True)
class CorpusStats:
    documents_seen: int
    documents_kept: int
    physical_lines: int
    content_tokens: int
    truncated_lines: int


def sample_trajectory_example(
    corpus, generator: torch.Generator, *, schedules: Sequence[Schedule] = STAGE1_SCHEDULES,
    max_active_rows: int | None = None,
) -> tuple[TrainingExample, Schedule]:
    """One complete commit trajectory of a sampled window: every cell ends up
    committed and the state records the round each was committed in, so one
    compact-layout forward supervises every cell under exactly the ideal it
    faced, the way causal masking gives an AR model every prefix at once."""

    return sample_trajectory_from_packed(corpus.sample_packed(generator), generator, schedules=schedules,
                                         max_active_rows=max_active_rows)


def sample_trajectory_from_packed(
    packed, generator: torch.Generator, *, schedules: Sequence[Schedule] = STAGE1_SCHEDULES,
    max_active_rows: int | None = None, blocked=None,
) -> tuple[TrainingExample, Schedule]:
    schedule = schedules[int(torch.randint(len(schedules), (), generator=generator).item())]
    total = packed.targets.numel()
    example = sample_packed_lattice(packed, num_committed=total - 1, schedule=schedule, generator=generator,
                                    max_active_rows=max_active_rows, blocked=blocked)
    # Commit whatever the schedule left so the trajectory covers the lattice.
    while True:
        frontier = example.state.frontier()
        if not frontier:
            break
        example.state.commit(frontier, [int(packed.targets[row, col].item()) for row, col in frontier])
    return example, schedule


def _sample_partial_example(
    corpus, generator: torch.Generator, *, require_boundary: bool, max_attempts: int = 256,
    max_active_rows: int | None = None,
) -> TrainingExample:
    """A partial order ideal (early / middle / mature with mass 40/40/20%) of
    a sampled window, for the fixed validation set."""

    for _ in range(max_attempts):
        packed = corpus.sample_packed(generator)
        initial = int(packed.initial_state().committed.sum().item())
        total = packed.targets.numel()
        bucket = int(torch.randint(5, (), generator=generator).item())
        low, high = ((0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0))[0 if bucket < 2 else 1 if bucket < 4 else 2]
        fraction = low + (high - low) * float(torch.rand((), generator=generator))
        num_committed = initial + min(int(fraction * (total - initial)), total - initial - 1)
        schedule = STAGE1_SCHEDULES[int(torch.randint(len(STAGE1_SCHEDULES), (), generator=generator).item())]
        example = sample_packed_lattice(packed, num_committed=num_committed, schedule=schedule, generator=generator,
                                        max_active_rows=max_active_rows)
        content_frontier = [c for c in example.state.frontier() if packed.content_mask[c]]
        if not content_frontier:
            continue
        if require_boundary and not any(col == 1 for _, col in content_frontier):
            continue
        return example
    raise RuntimeError("could not sample an order ideal with a content frontier target")


def build_validation_examples(corpus, count: int, *, seed: int,
                              max_active_rows: int | None = None) -> list[TrainingExample]:
    """Fixed held-out examples; the first quarter must have a line start on
    the frontier. Unchanged since the first runs so validation numbers stay
    comparable across checkpoints."""

    if count <= 0:
        raise ValueError("validation example count must be positive")
    generator = torch.Generator().manual_seed(seed)
    boundary_examples = max(1, count // 4)
    return [_sample_partial_example(corpus, generator, require_boundary=index < boundary_examples,
                                    max_active_rows=max_active_rows)
            for index in range(count)]
