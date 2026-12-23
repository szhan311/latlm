"""Batch operations over a list: N items in the prompt, one row per item,
every row computable from its own item alone -- the independent end of the
main claim's curve, in natural language and with the same row shape as the
chains (operand early, result late), so the only thing that differs from
the dependent tasks is where the operand comes from.

    Ann checks her coins. item 1: 7 and 12; item 2: 9 and 4; ...
    -> Item 1: between 7 and 12, the larger is 12, and 7 plus 12 makes 19.
       Item 2: between 9 and 4, the larger is 9, and 9 plus 4 makes 13.
       ...
       Ann checked 4 items.

  python -m latlm.list_batch
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Iterator

import torch

from .arith_chain import ArithDataset as ListDataset  # noqa: F401
from .running_state import ITEMS, NAMES, SPLIT_BASE

ROW = re.compile(r"^Item (\d+): between (\d+) and (\d+), the larger is (\d+), and (\d+) plus (\d+) makes (\d+)\.$")


@dataclass(frozen=True)
class ListExample:
    question: str
    steps: tuple[str, ...]
    answer: str
    pairs: tuple[tuple[int, int], ...]


def example(index: int, *, depth: int) -> ListExample:
    g = torch.Generator().manual_seed(5101 + index)
    name, _ = NAMES[int(torch.randint(len(NAMES), (), generator=g))]
    item = ITEMS[int(torch.randint(len(ITEMS), (), generator=g))]
    pairs, steps = [], []
    for k in range(1, depth + 1):
        a, b = (int(torch.randint(1, 16, (), generator=g)) for _ in range(2))
        while b == a:
            b = int(torch.randint(1, 16, (), generator=g))
        pairs.append((a, b))
        steps.append(f"Item {k}: between {a} and {b}, the larger is {max(a, b)}, and {a} plus {b} makes {a + b}.")
    question = f"{name} checks her {item}. " + "; ".join(f"item {k}: {a} and {b}" for k, (a, b) in enumerate(pairs, 1)) + "."
    return ListExample(question, tuple(steps), f"{name} checked {depth} items.", tuple(pairs))


def judge(example: ListExample, rows: list[str]) -> bool:
    if len(rows) != len(example.steps) + 1:
        return False
    for k, (text, (a, b)) in enumerate(zip(rows[:-1], example.pairs), start=1):
        m = ROW.match(text.strip())
        if not m:
            return False
        idx, x, y, larger, x2, y2, total = (int(v) for v in m.groups())
        if idx != k or (x, y) != (a, b) or larger != max(a, b) or (x2, y2) != (a, b) or total != a + b:
            return False
    return rows[-1].strip() == example.answer


def iter_list(split: str = "train", limit: int | None = None, *,
              depths: tuple[int, ...] = (3, 4, 5, 6, 7, 8)) -> Iterator[ListExample]:
    base = SPLIT_BASE[split]
    count = limit if limit is not None else (50_000 if split == "train" else 300)
    for i in range(count):
        yield example(base + i, depth=depths[i % len(depths)])


def dependency_prefix(ex, packed, tokenizer, specials) -> dict:
    return {}  # nothing depends on anything


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    for ex in iter_list("validation", 2):
        print(ex.question)
        for step in ex.steps:
            print("   ", step)
        print("   ", ex.answer, "| consistent:", judge(ex, [*ex.steps, ex.answer]))


if __name__ == "__main__":
    main()
