"""Running-total word problems: a natural-language chain in which the result
of row k sits at the END of row k and row k+1 needs it at its START.

  dependent    Tom starts with 8 marbles. event 1: finds 5; event 2: gives away 4; ...
               -> "Event 1: from 8, Tom finds 5 marbles, and 8 plus 5 makes 13."
                  "Event 2: from 13, Tom gives away 4 marbles, and 13 minus 4 makes 9."
  independent  Tom counts marbles. pair 1: 8 and 5; pair 2: 3 and 9; ...
               -> "Pair 1: from 8, Tom adds 5 marbles, and 8 plus 5 makes 13."
                  "Pair 2: from 3, Tom adds 9 marbles, and 3 plus 9 makes 12."

Rows are numbered, in the prompt and in the row, so a row knows which
event or pair is its own without counting the rows above (the unnamed
first version left the independent regime at 84% sequential / 32% fixed:
the model indexed the prompt by reading the rows above, a dependence the
task did not intend).
Same surface form and answer row; the only difference is where a row's
first number comes from: the prompt (independent) or the end of the row
above (dependent). Under a fixed line-parallel schedule row k+1's "From N"
is committed when row k is three cells in -- long before row k's result
exists -- so the schedule has to guess it; a deferring decoder holds that
cell until the row above has ended. In latlm.arith_chain the value is used
at the SAME column it is produced in, so the lattice's precedence rule
delivers it just in time and fixed decoding is mostly right; this task is
the geometry where it cannot be. Totals stay within 0..30 (one token
each) and the prompt fixes the whole plan, so every row is determined and
reference-based evaluation is sound.

  python -m latlm.running_state
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch

from .arith_chain import ArithDataset as RunningDataset  # noqa: F401  (same (question, steps, answer) layout)

NAMES = (("Tom", "he"), ("Ann", "she"), ("Sam", "he"), ("Mia", "she"), ("Ben", "he"), ("Zoe", "she"))
ITEMS = ("marbles", "apples", "coins", "cards", "stamps", "shells")
SPLIT_BASE = {"train": 0, "validation": 300_000, "test": 400_000}
LIMIT = 30  # largest running total; 0..32 are single tokens under tokenizers/base


@dataclass(frozen=True)
class RunningExample:
    question: str
    steps: tuple[str, ...]
    answer: str


def _dependent(index: int, depth: int, *, limit: int = LIMIT, max_delta: int = 6) -> RunningExample:
    """`limit` caps the running total (30: single-token numbers) and
    `max_delta` the step size; larger values make the running value
    expensive to recompute from the prompt in one shot."""
    g = torch.Generator().manual_seed(4111 + index)
    name, _ = NAMES[int(torch.randint(len(NAMES), (), generator=g))]
    item = ITEMS[int(torch.randint(len(ITEMS), (), generator=g))]
    lo, hi = (5, 16) if limit == LIMIT else (limit // 6, limit // 3 + 1)
    start = total = int(torch.randint(lo, hi, (), generator=g))
    events, steps = [], []
    for _ in range(depth):
        delta = int(torch.randint(1, max_delta + 1, (), generator=g))
        can_gain, can_lose = total + delta <= limit, total - delta >= 0
        gain = bool(torch.randint(2, (), generator=g)) if can_gain and can_lose else can_gain
        previous, total = total, total + delta if gain else total - delta
        verb, op = ("finds", "plus") if gain else ("gives away", "minus")
        k = len(steps) + 1
        events.append(f"event {k}: {verb} {delta}")
        steps.append(f"Event {k}: from {previous}, {name} {verb} {delta} {item}, and {previous} {op} {delta} makes {total}.")
    question = f"{name} starts with {start} {item}. " + "; ".join(events) + "."
    return RunningExample(question, tuple(steps), f"{name} ends with {total} {item}.")


def _independent(index: int, depth: int, *, limit: int = LIMIT, max_delta: int = 6) -> RunningExample:
    g = torch.Generator().manual_seed(4111 + index)
    name, _ = NAMES[int(torch.randint(len(NAMES), (), generator=g))]
    item = ITEMS[int(torch.randint(len(ITEMS), (), generator=g))]
    top = 16 if limit == LIMIT else limit // 2 + 1
    pairs, steps = [], []
    for _ in range(depth):
        a, b = (int(torch.randint(1, top, (), generator=g)) for _ in range(2))
        k = len(steps) + 1
        pairs.append(f"pair {k}: {a} and {b}")
        steps.append(f"Pair {k}: from {a}, {name} adds {b} {item}, and {a} plus {b} makes {a + b}.")
    question = f"{name} counts {item}. " + "; ".join(pairs) + "."
    return RunningExample(question, tuple(steps), f"{name} has {a + b} {item} in the last line.")


def dependency_prefix(example: RunningExample, packed, tokenizer, specials) -> dict[int, int]:
    """Rows whose opening depends on the row above -- every dependent event
    row after the first, and the answer row -- mapped to the column of their
    running total (the number after "from", or the answer's number): that
    cell waits for the row above's <eol>; the row's header does not.
    Independent (pair) rows: no entry."""

    dependent_chain = example.steps[0].startswith("Event ")
    if not dependent_chain:
        return {}
    context_rows = packed.targets.shape[0] - len(example.steps) - 1
    prefix = {}
    for k in range(1, len(example.steps) + 1):  # event rows 2.., then the answer row
        row = context_rows + k
        tokens = [tokenizer.decode([int(t)]).strip() for t in packed.targets[row]]
        start = tokens.index("from") if "from" in tokens else 0
        for col in range(start + 1, len(tokens)):
            if tokens[col].isdigit():
                prefix[row] = col
                break
    return prefix


def iter_running(split: str = "train", limit: int | None = None, *, dependent: bool | None = None,
                 depths: tuple[int, ...] = (3, 4, 5, 6, 7, 8), value_limit: int = LIMIT,
                 max_delta: int = 6) -> Iterator[RunningExample]:
    """dependent=None alternates both regimes (the training mix)."""

    base = SPLIT_BASE[split]
    count = limit if limit is not None else (50_000 if split == "train" else 300)
    for i in range(count):
        flag = (i % 2 == 0) if dependent is None else dependent
        # In the mix, consecutive examples pair one dependent with one independent
        # chain of the SAME depth; indexing depth by i alone gave every dependent
        # chain an odd depth and every independent one an even depth.
        depth = depths[(i // 2 if dependent is None else i) % len(depths)]
        yield (_dependent if flag else _independent)(base + i, depth, limit=value_limit, max_delta=max_delta)


def iter_running_dep(split: str = "train", limit: int | None = None):
    return iter_running(split, limit, dependent=True)


def iter_running_ind(split: str = "train", limit: int | None = None):
    return iter_running(split, limit, dependent=False)


if __name__ == "__main__":
    for example in iter_running("validation", 4):
        print(example.question)
        for step in example.steps:
            print("   ", step)
        print("   ", example.answer)
