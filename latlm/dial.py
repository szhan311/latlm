"""The dependence dial: running-total word problems whose rows depend on the
row above with probability `density`, in one of two kinds.

Every row has the same shape -- operand early, result late:

    Event k: from <operand>, <name> <verb> <delta> <item>, and <operand> <op> <delta> makes <result>.

An *independent* row's operand is a number the prompt gives under the
row's own label ("Event 3 starts from 11: finds 3"); a *dependent* row's
operand is the previous row's result ("Event 3 continues: ...").

  computable   a dependent row's event is stated ("continues: finds 3"), so
               its result is a deterministic function of the prompt -- a
               model may compute it without the row above, or guess.
  choice       a dependent row offers two events ("continues: finds 3 or
               gives away 2") and the solution takes either; every later
               dependent row continues from whatever was taken, which the
               prompt cannot tell it -- the dependence is informational.
               `forks` such rows per problem; every one of the 2^forks
               branches is checked to stay within 0..30, so all of them are
               writable and a model that cannot read what it wrote must
               guess once per fork.

Scoring is by consistency (`judge`), not by matching a reference: each row
must open with the right operand (the prompt's number, or the row above's
result), take an allowed event, restate the operand, compute correctly, and
the answer row must state the last result. For the computable kind this is
equivalent to matching the reference; for the choice kind it is the only
sound criterion. Totals stay within 0..30 (one token each).

  python -m latlm.dial --density 0.5 --kind choice
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Iterator

import torch

from .arith_chain import ArithDataset as DialDataset  # noqa: F401  (same (question, steps, answer) layout)
from .running_state import ITEMS, LIMIT, NAMES, SPLIT_BASE

ROW = re.compile(r"^Event (\d+): from (\d+), (\w+) (finds|gives away) (\d+) (\w+), and (\d+) (plus|minus) (\d+) makes (\d+)\.$")
ANSWER = re.compile(r"^(\w+) ends with (\d+) (\w+)\.$")


@dataclass(frozen=True)
class DialExample:
    question: str
    steps: tuple[str, ...]
    answer: str
    # per row: (dependent, given operand or None, allowed events as ((verb, delta), ...))
    spec: tuple[tuple[bool, int | None, tuple[tuple[str, int], ...]], ...]


def _event(g, total):
    delta = int(torch.randint(1, 7, (), generator=g))
    can_gain, can_lose = total + delta <= LIMIT, total - delta >= 0
    gain = bool(torch.randint(2, (), generator=g)) if can_gain and can_lose else can_gain
    return ("finds" if gain else "gives away"), delta


def _apply(total, verb, delta):
    return total + delta if verb == "finds" else total - delta


def _chain(g, *, density, depth):
    """Deterministic chain: per row (dependent, operand, event, result)."""
    start = int(torch.randint(5, 16, (), generator=g))
    total, rows = start, []
    for k in range(1, depth + 1):
        dependent = k > 1 and float(torch.rand((), generator=g)) < density
        operand = total if dependent else (start if k == 1 else int(torch.randint(5, 16, (), generator=g)))
        event = _event(g, operand)
        total = _apply(operand, *event)
        rows.append((dependent, operand, event, total))
    return start, rows


def _branches_ok(rows, alternatives):
    """Does every combination of the offered events keep every total in
    range? `alternatives` maps a forked row to its second event."""
    forks = sorted(alternatives)
    for mask in range(1 << len(forks)):
        taken = {k: alternatives[k] if (mask >> b) & 1 else rows[k][2]
                 for b, k in enumerate(forks)}
        total = None
        for k, (dependent, operand, event, _) in enumerate(rows):
            total = _apply(total if dependent else operand, *taken.get(k, event))
            if not 0 <= total <= LIMIT:
                return False
    return True


def example(index: int, *, density: float, kind: str, depth: int, forks: int = 1) -> DialExample:
    """`choice`: `forks` dependent rows each offer two events and the
    reference takes either; every later dependent row continues from the
    result actually taken, so the prompt cannot say what it is. Every
    combination of branches is checked to stay within 0..LIMIT, so all of
    them are writable and each fork costs an unreadable guess."""

    g = torch.Generator().manual_seed(9001 + index)
    name, _ = NAMES[int(torch.randint(len(NAMES), (), generator=g))]
    item = ITEMS[int(torch.randint(len(ITEMS), (), generator=g))]
    for attempt in range(400):
        start, rows = _chain(g, density=density, depth=depth)
        options = [(event,) for _, _, event, _ in rows]
        if kind == "choice" and forks:
            candidates = [i for i, (dependent, _, _, _) in enumerate(rows) if dependent]
            if len(candidates) < forks:
                continue  # too few dependent rows in this draw
            order = torch.randperm(len(candidates), generator=g)[:forks]
            picked = sorted(candidates[int(i)] for i in order)
            alternatives = {}
            for fork in picked:
                for _ in range(20):
                    trial = _event(g, rows[fork][1])
                    if trial != rows[fork][2]:
                        alternatives[fork] = trial
                        break
            if len(alternatives) < forks or not _branches_ok(rows, alternatives):
                continue  # resample the chain
            for fork, alternative in alternatives.items():
                pair = [rows[fork][2], alternative]
                if bool(torch.randint(2, (), generator=g)):
                    pair.reverse()
                options[fork] = tuple(pair)
        break
    else:
        raise ValueError(f"no depth-{depth} chain admits {forks} forks at density {density}")
    clauses, steps, spec = [], [], []
    for k, ((dependent, operand, (verb, delta), result), opts) in enumerate(zip(rows, options), start=1):
        head = "continues" if dependent else f"starts from {operand}"
        clauses.append(f"Event {k} {head}: " + " or ".join(f"{v} {d}" for v, d in opts) + ".")
        op = "plus" if verb == "finds" else "minus"
        steps.append(f"Event {k}: from {operand}, {name} {verb} {delta} {item}, and {operand} {op} {delta} makes {result}.")
        spec.append((dependent, None if dependent else operand, opts))
    question = f"{name} starts with {start} {item}. " + " ".join(clauses)
    return DialExample(question, tuple(steps), f"{name} ends with {rows[-1][3]} {item}.", tuple(spec))


def judge(example: DialExample, rows: list[str]) -> bool:
    """Consistency of a decoded solution (rows = the reasoning rows' text,
    answer row last)."""

    if len(rows) != len(example.steps) + 1:
        return False
    previous = None
    for k, (text, (dependent, given, options)) in enumerate(zip(rows[:-1], example.spec), start=1):
        m = ROW.match(text.strip())
        if not m:
            return False
        idx, operand, verb, delta, restated, op, delta2, result = (
            int(m[1]), int(m[2]), m[4], int(m[5]), int(m[7]), m[8], int(m[9]), int(m[10]))
        expected_operand = previous if dependent else given
        if idx != k or operand != expected_operand or restated != operand or delta2 != delta:
            return False
        if (verb, delta) not in options or op != ("plus" if verb == "finds" else "minus"):
            return False
        if result != _apply(operand, verb, delta):
            return False
        previous = result
    m = ANSWER.match(rows[-1].strip())
    return bool(m) and int(m[2]) == previous


def iter_dial(split: str = "train", limit: int | None = None, *, density: float, kind: str,
              depths: tuple[int, ...] = (3, 4, 5, 6, 7, 8),
              forks: tuple[int, ...] | int = 1) -> Iterator[DialExample]:
    """`forks` may be one count or a tuple to cycle over, so a training
    mixture spans fork counts the way `depths` spans lengths."""
    if kind not in ("computable", "choice"):
        raise ValueError(f"unknown kind {kind}")
    counts = (forks,) if isinstance(forks, int) else tuple(forks)
    base = SPLIT_BASE[split]
    count = limit if limit is not None else (50_000 if split == "train" else 300)
    for i in range(count):
        yield example(base + i, density=density, kind=kind, depth=depths[i % len(depths)],
                      forks=counts[i % len(counts)])


def dependency_prefix(ex: DialExample, packed, tokenizer, specials) -> dict[int, int]:
    """For --respect-dependence: a dependent row's operand cell waits for
    the row above's <eol>; the answer row's number waits for the last row.
    Headers ("Event k: from") are determined by the prompt and do not wait."""

    context_rows = packed.targets.shape[0] - len(ex.steps) - 1
    prefix = {}
    for k in range(len(ex.steps) + 1):
        dependent = (k < len(ex.steps) and ex.spec[k][0]) or k == len(ex.steps)
        if not dependent:
            continue
        row = context_rows + k
        tokens = [tokenizer.decode([int(t)]).strip() for t in packed.targets[row]]
        start = tokens.index("from") if "from" in tokens else 0
        for col in range(start + 1, len(tokens)):
            if tokens[col].isdigit():
                prefix[row] = col
                break
    return prefix


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--density", type=float, default=0.5)
    p.add_argument("--kind", choices=("computable", "choice"), default="choice")
    p.add_argument("--forks", type=int, nargs="+", default=[1])
    args = p.parse_args()
    for ex in iter_dial("validation", 3, density=args.density, kind=args.kind,
                        forks=tuple(args.forks)):
        print(ex.question)
        for step in ex.steps:
            print("   ", step)
        print("   ", ex.answer, "| reference consistent:", judge(ex, [*ex.steps, ex.answer]))


if __name__ == "__main__":
    main()
