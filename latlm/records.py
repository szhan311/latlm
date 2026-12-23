"""Records to sentences: a natural-language batch task with no dependence
between rows. The prompt lists N records; row k turns record k into a
sentence, following a template chosen by the record's kind.

    record 1: Ann, 23, Rome, teacher; record 2: Tom, 19, Oslo, student; ...
    -> Record 1: Ann is 23 years old, lives in Rome and works as a teacher.
       Record 2: Tom is 19 years old, lives in Oslo and is a student.
       ...
       That is 4 records.

Scored by exact match per row. Ages 18..30 are single tokens.

  python -m latlm.records
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Iterator

import torch

from .arith_chain import ArithDataset as RecordsDataset  # noqa: F401
from .running_state import SPLIT_BASE

PEOPLE = ("Ann", "Tom", "Sam", "Mia", "Ben", "Zoe", "Lee", "Eva", "Max", "Ivy", "Joe", "Amy")
CITIES = ("Rome", "Oslo", "Lima", "Cork", "Bath", "Nice", "York", "Kyoto", "Delhi", "Cairo")
JOBS = ("teacher", "baker", "nurse", "driver", "farmer", "painter", "cook", "guard")
STUDENT = "student"
ROW = re.compile(r"^Record (\d+): (\w+) is (\d+) years old, lives in (\w+) and (works as a (\w+)|is a student)\.$")


@dataclass(frozen=True)
class RecordsExample:
    question: str
    steps: tuple[str, ...]
    answer: str
    records: tuple[tuple[str, int, str, str], ...]


def sentence(k: int, name: str, age: int, city: str, job: str) -> str:
    tail = "is a student" if job == STUDENT else f"works as a {job}"
    return f"Record {k}: {name} is {age} years old, lives in {city} and {tail}."


def example(index: int, *, depth: int) -> RecordsExample:
    g = torch.Generator().manual_seed(6203 + index)
    records = []
    for _ in range(depth):
        name = PEOPLE[int(torch.randint(len(PEOPLE), (), generator=g))]
        age = int(torch.randint(18, 31, (), generator=g))
        city = CITIES[int(torch.randint(len(CITIES), (), generator=g))]
        job = STUDENT if bool(torch.randint(3, (), generator=g) == 0) else JOBS[int(torch.randint(len(JOBS), (), generator=g))]
        records.append((name, age, city, job))
    question = "; ".join(f"record {k}: {n}, {a}, {c}, {j}" for k, (n, a, c, j) in enumerate(records, 1)) + "."
    steps = tuple(sentence(k, *r) for k, r in enumerate(records, 1))
    return RecordsExample(question, steps, f"That is {depth} records.", tuple(records))


def judge(example: RecordsExample, rows: list[str]) -> bool:
    if len(rows) != len(example.steps) + 1:
        return False
    return all(r.strip() == s for r, s in zip(rows[:-1], example.steps)) and rows[-1].strip() == example.answer


def iter_records(split: str = "train", limit: int | None = None, *,
                 depths: tuple[int, ...] = (3, 4, 5, 6, 7, 8)) -> Iterator[RecordsExample]:
    base = SPLIT_BASE[split]
    count = limit if limit is not None else (50_000 if split == "train" else 300)
    for i in range(count):
        yield example(base + i, depth=depths[i % len(depths)])


def dependency_prefix(ex, packed, tokenizer, specials) -> dict:
    return {}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    for ex in iter_records("validation", 2):
        print(ex.question)
        for s in ex.steps:
            print("   ", s)
        print("   ", ex.answer, "| judge(ref):", judge(ex, [*ex.steps, ex.answer]))


if __name__ == "__main__":
    main()
