"""Synthetic arithmetic chains with a controllable dependency structure.

Both regimes here are deterministic functions of the given row — the
difference is circuit depth, not information:

  independent  u3 = c + d = 7      one addition from the givens (depth 1)
  dependent    u3 = u2 + d = 7     the running value: depth k at row k

All addition is modulo 10, so every value is a single digit — one token under
any BPE — and the task is pure computation, never number tokenization. (A
first version used unbounded sums; the model learned the format perfectly and
the arithmetic not at all, with two-digit values splitting inconsistently
into tokens. Modular chains are also the standard hard-serial construction:
the dependent value at row k is a k-term modular sum with no low-depth
shortcut a small model is likely to find.)

The answer row is a copy of the last derived value in both regimes, so under
raster decoding it is trivial; under a fixed parallel schedule it must be
computed from the givens at whatever depth the regime dictates. The
falsifiable prediction: a mixture-trained model keeps fixed decoding lossless
on independent chains at any length, while on dependent chains losslessness
degrades as the chain deepens past what one pass can absorb. If dependent
chains also stay lossless, depth-8 addition is within one-pass reach and the
instrument must be deepened before any scheduling claim is made.

  python -m latlm.arith_chain --inspect
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Iterator

import torch

from .pretraining import StructuralTokens
from .task_layout import render  # same (question, steps, answer) layout


@dataclass(frozen=True)
class ArithExample:
    question: str
    steps: tuple[str, ...]
    answer: str
    # mixed chains only: per row (kind, name, left, right, allowed results);
    # `allowed` has two digits for a free-choice row, one otherwise. Empty for
    # the deterministic chains, whose rows are scored by exact match.
    spec: tuple = ()


GIVEN_NAMES = ("a", "b", "c", "d", "e")
SPLIT_BASE = {"train": 0, "validation": 300_000, "test": 400_000}


def _example(index: int, *, dependent: bool, depth: int, mode: str | None = None,
             dep: float = 0.6, choice: float = 0.0) -> ArithExample:
    if mode == "mixed":
        return _mixed_example(index, depth=depth, dep=dep, choice=choice)
    generator = torch.Generator().manual_seed(797 + index)
    givens = torch.randint(2, 10, (len(GIVEN_NAMES),), generator=generator).tolist()
    values = dict(zip(GIVEN_NAMES, givens))
    equations = []
    previous = None
    for k in range(1, depth + 1):
        picks = torch.randint(0, len(GIVEN_NAMES), (2,), generator=generator).tolist()
        right = GIVEN_NAMES[picks[1]]
        if dependent and previous is not None:
            left = previous
        else:
            left = GIVEN_NAMES[picks[0]]
        name = f"u{k}"
        values[name] = (values[left] + values[right]) % 10
        equations.append((name, left, right))
        previous = name
    # The plan (equations without values) goes into the prompt, so every
    # derivation row is uniquely determined: restate the equation, compute the
    # value. Without this the operand choices are unpredictable noise, the
    # model invents its own chain, and reference-based evaluation is unsound
    # -- the failure mode of the first two versions of this generator.
    question = ("given " + " ".join(f"{n}={v}" for n, v in zip(GIVEN_NAMES, givens))
                + " ; plan " + " ; ".join(f"{n} = {l} + {r}" for n, l, r in equations))
    steps = tuple(f"{n} = {l} + {r} = {values[n]}" for n, l, r in equations)
    return ArithExample(
        question=question,
        steps=steps,
        answer=f"answer = {previous} = {values[previous]}",
    )


def _mixed_example(index: int, *, depth: int, dep: float = 0.6, choice: float = 0.0) -> ArithExample:
    """One output with three kinds of rows and a merging answer.

    Independent rows (u = a + b) can be committed at any time; dependent rows
    (u = u_prev + b) need the previous result only in their last digit;
    *restating* rows (u = [u_prev] + b, rendered u = [7] + b = 2) need it in
    their fourth token, which a waterfall reaches long before the row above
    ends -- a dependent cell in the middle of the trace that no fixed rule
    about the answer row can protect. The answer adds the last result to an
    earlier independent one. Kinds are drawn per row, so the amount of
    waiting a correct decode needs varies within one output. `dep` is the
    probability that a row (after the first) needs the previous result, split
    equally between dependent and restating rows; 0.6 is the paper's default.

    `choice` > 0 adds *free-choice* rows: one row per problem (drawn among
    rows 2..depth-1), plus any other would-be independent row with that
    probability, becomes "u3 = c or d", whose result is either given's value
    -- the reference picks one at random -- and the row after it is always a
    restating row, so the picked digit is needed at the next row's fourth
    token and exists nowhere but in the written row.
    A waterfall that reaches that token before the choice row's result must
    guess; no amount of training recovers it from the prompt. Such examples
    are scored by consistency (`judge_mixed`), not by reference match.
    """
    generator = torch.Generator().manual_seed(1301 + index)
    givens = torch.randint(2, 10, (len(GIVEN_NAMES),), generator=generator).tolist()
    values = dict(zip(GIVEN_NAMES, givens))
    rows, previous, independents = [], None, []
    forced = int(torch.randint(2, depth, (1,), generator=generator)) if choice > 0 else None
    for k in range(1, depth + 1):
        picks = torch.randint(0, len(GIVEN_NAMES), (2,), generator=generator).tolist()
        right = GIVEN_NAMES[picks[1]]
        draw = torch.rand(1, generator=generator).item()
        kind = "ind" if k == 1 or draw < 1 - dep else "dep" if draw < 1 - dep / 2 else "restate"
        if rows and rows[-1][1] == "choice":
            kind = "restate"  # the row after a free choice consumes it
        elif k == forced or (kind == "ind" and 1 < k < depth and choice > 0
                             and torch.rand(1, generator=generator).item() < choice):
            kind = "choice"
        left = previous if kind in ("dep", "restate") else GIVEN_NAMES[picks[0]]
        name = f"u{k}"
        if kind == "choice" and values[left] == values[right]:  # a choice between equal values is no choice
            different = [n for n in GIVEN_NAMES if values[n] != values[left]]
            if different:
                right = different[0]
            else:
                kind = "ind"  # all five givens equal: no free choice is possible in this problem
        if kind == "choice":
            pick = int(torch.randint(0, 2, (1,), generator=generator))
            values[name] = values[(left, right)[pick]]
        else:
            values[name] = (values[left] + values[right]) % 10
        rows.append((name, kind, left, right))
        if kind == "ind":
            independents.append(name)
        previous = name
    other = independents[int(torch.randint(0, len(independents), (1,), generator=generator))]
    if other == previous:  # the last row is itself independent: merge with the first row instead
        other = "u1"
    plan = [f"{n} = [{l}] + {r}" if kind == "restate" else f"{n} = {l} or {r}" if kind == "choice" else f"{n} = {l} + {r}"
            for n, kind, l, r in rows]
    question = ("given " + " ".join(f"{n}={v}" for n, v in zip(GIVEN_NAMES, givens))
                + " ; plan " + " ; ".join(plan) + f" ; answer = {previous} + {other}")
    steps = tuple(f"{n} = [{values[l]}] + {r} = {values[n]}" if kind == "restate"
                  else f"{n} = {l} or {r} = {values[n]}" if kind == "choice" else f"{n} = {l} + {r} = {values[n]}"
                  for n, kind, l, r in rows)
    spec = tuple((kind, n, l, r, (values[l], values[r]) if kind == "choice" else (values[n],)) for n, kind, l, r in rows)
    if not any(kind == "choice" for kind, *_ in spec):
        spec = ()  # deterministic: scored by exact match, as before
    return ArithExample(question=question, steps=steps,
                        answer=f"answer = {previous} + {other} = {(values[previous] + values[other]) % 10}", spec=spec)


def judge_mixed(example: ArithExample, rows: list[str]) -> dict:
    """Consistency scoring for mixed chains with free-choice rows. Each row
    must be the reference row except that a choice row may take either
    allowed digit, and every later row that reads a written value (a
    dependent or restating row, and the answer) must agree with the digit
    actually written. Same keys as the exact-match scorer."""
    givens = dict(item.split("=") for item in example.question.split(" ; ")[0].removeprefix("given ").split())
    written, correct = {}, []
    for i, (kind, name, left, right, allowed) in enumerate(example.spec):
        text = rows[i].strip() if i < len(rows) - 1 else ""
        ok = False
        if kind == "ind":
            ok = text == example.steps[i]
        elif kind == "choice":
            ok = any(text == f"{name} = {left} or {right} = {v}" for v in allowed)
        elif written.get(left) is not None:
            value = (written[left] + int(givens[right])) % 10
            ok = text == (f"{name} = [{written[left]}] + {right} = {value}" if kind == "restate"
                          else f"{name} = {left} + {right} = {value}")
        correct.append(ok)
        written[name] = int(text.rsplit(" = ", 1)[1]) if ok else None
    last, other = example.answer.split(" = ")[1].split(" + ")
    answer = (bool(rows) and written.get(last) is not None and written.get(other) is not None
              and rows[-1].strip() == f"answer = {last} + {other} = {(written[last] + written[other]) % 10}")
    full = len(rows) == len(example.steps) + 1 and all(correct) and answer
    exact = bool(rows) and rows[-1].strip() == example.answer
    return {"full_trace_correct": full, "answer_correct": answer, "reference_answer_exact": exact,
            "row_correct": correct, "source_correct": [], "local_transition_correct": [],
            "first_error_step": next((i + 1 for i, ok in enumerate(correct) if not ok), None),
            "row_errors": [None if ok else "row_mismatch" for ok in correct]}


def iter_arith(split: str = "train", limit: int | None = None, *,
               dependent: bool | None = None,
               depths: tuple[int, ...] = (3, 4, 5, 6, 7, 8),
               mode: str | None = None, dep: float = 0.6, choice: float = 0.0) -> Iterator[ArithExample]:
    """dependent=None alternates both regimes (the training mix); mode="mixed"
    draws the mixed-structure problems instead (dependent is then ignored),
    with dependence density `dep` and free-choice probability `choice`."""

    base = SPLIT_BASE[split]
    count = limit if limit is not None else (50_000 if split == "train" else 300)
    for i in range(count):
        if mode == "mixed":
            yield _example(base + i, dependent=False, depth=depths[i % len(depths)], mode="mixed", dep=dep, choice=choice)
            continue
        flag = (i % 2 == 0) if dependent is None else dependent
        # In the mix, consecutive examples pair one dependent with one independent
        # chain of the SAME depth; indexing depth by i alone gave every dependent
        # chain an odd depth and every independent one an even depth.
        depth = depths[(i // 2 if dependent is None else i) % len(depths)]
        yield _example(base + i, dependent=flag, depth=depth)


def iter_arith_dep(split: str = "train", limit: int | None = None):
    return iter_arith(split, limit, dependent=True)


def iter_arith_ind(split: str = "train", limit: int | None = None):
    return iter_arith(split, limit, dependent=False)


class ArithDataset(torch.utils.data.Dataset):
    """Rendered chains, sampled at a random point of a commit order."""

    def __init__(self, examples, tokenizer, specials, *, cols, context_rows, seed,
                 schedules=("row", "lclm"), supervise_rules=False, dependency=None):
        """`dependency(example, packed, tokenizer, specials)` -> {row: last
        column that must wait for the row above's <eol>}; when given, the
        sampled commit orders respect it (data.sample_order_ideal blocked=)."""
        self.packed, self.blocked = [], []
        for example in examples:
            rendered = render(example, tokenizer, specials,
                              cols=cols, context_rows=context_rows,
                              supervise_rules=supervise_rules)
            if rendered is not None:
                self.packed.append(rendered)
                self.blocked.append(None if dependency is None
                                    else _wait_for_row_above(dependency(example, rendered, tokenizer, specials),
                                                             rendered, specials))
        self.seed = seed
        self.schedules = tuple(schedules)

    def __len__(self) -> int:
        return len(self.packed)

    def __getitem__(self, index: int):
        from .pretraining import sample_trajectory_from_packed

        generator = torch.Generator().manual_seed(self.seed + index)
        packed = self.packed[index % len(self.packed)]
        return sample_trajectory_from_packed(packed, generator, schedules=self.schedules,
                                             blocked=self.blocked[index % len(self.packed)])


def _wait_for_row_above(prefix: dict, packed, specials):
    """Frontier filter. `prefix[r]` names the cells of row r that must wait
    for another row's <eol>: `col` (that cell, waiting for row r-1),
    `(source_row, col)`, or `(source_row, first_col, last_col)`. Only the
    cells that carry the dependence are blocked -- a row's header is
    determined by the prompt and must be trained under every ideal, or the
    model has no idea what a row starts with while the row above is open."""
    rules = {}
    for r, v in prefix.items():
        if isinstance(v, tuple) and len(v) == 3:
            rules[r] = v
        elif isinstance(v, tuple):
            rules[r] = (v[0], v[1], v[1])
        else:
            rules[r] = (r - 1, v, v)

    def blocked(state, cell):
        r, c = cell
        if r not in rules:
            return False
        src, lo, hi = rules[r]
        return lo <= c <= hi and not _row_ended(state, packed, specials, src)
    return blocked


def _row_ended(state, packed, specials, row):
    eol = (packed.targets[row] == specials.eol).nonzero()
    return bool(state.committed[row, int(eol[0])]) if len(eol) else True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cols", type=int, default=32)
    parser.add_argument("--context-rows", type=int, default=3)
    parser.add_argument("--tokenizer-name", default="tokenizers/tasks")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()

    from .stage1 import Stage1ExperimentConfig, _load_tokenizer

    tokenizer = _load_tokenizer(Stage1ExperimentConfig(
        tokenizer_name=args.tokenizer_name, local_files_only=True))
    specials = StructuralTokens.from_tokenizer(tokenizer)

    for name, it in (("dependent", iter_arith_dep("train", 200)),
                     ("independent", iter_arith_ind("train", 200)),
                     ("mixed", iter_arith("train", 200, mode="mixed"))):
        fits = total = rows = 0
        for example in it:
            total += 1
            packed = render(example, tokenizer, specials,
                            cols=args.cols, context_rows=args.context_rows)
            if packed is not None:
                fits += 1
                rows += packed.targets.shape[0]
        print(json.dumps({"regime": name, "examples": total, "rendered": fits,
                          "mean_rows": rows / max(fits, 1)}))
    example = _example(0, dependent=True, depth=4)
    print(json.dumps({"sample": [example.question, *example.steps, example.answer]}))


if __name__ == "__main__":
    main()
