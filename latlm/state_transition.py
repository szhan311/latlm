"""Random, prompt-specified finite-state computations with paired local controls.

No arithmetic or hidden random choices: each operation is a fresh permutation.
``chain`` and ``independent`` have identical reference traces; the latter gives
each operation's input in the prompt. ``local`` extracts one of those operations.
``interleaved`` alternates two chains. Mixed training balances modes and depths.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import re

from .arith_chain import ArithDataset as StateDataset

VERSION = "state-transition-v1"
MODES = ("local", "independent", "chain", "interleaved")
SPLIT_BASE = {"train": 0, "validation": 300_000, "test": 400_000}
ROW = re.compile(r"^Step (\d+): chain (\d+) at (\d+) applies ([FG]) to reach (\d+)\.$")


@dataclass(frozen=True)
class StateExample:
    question: str
    steps: tuple[str, ...]
    answer: str
    item_id: str
    family_id: str
    mode: str
    depth: int
    tables: tuple[tuple[int, ...], ...]
    operations: tuple[int, ...]
    chains: tuple[int, ...]
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    source_steps: tuple[int | None, ...]
    local_step: int | None = None


def example(index: int, *, depth: int, states: int = 8, mode: str = "chain",
            sorted_rules: bool = False) -> StateExample:
    """`sorted_rules` lists the table in canonical order, so a lookup is a
    positional read rather than a content-addressed search over shuffled
    entries; the dependency structure is untouched."""
    if mode not in MODES or depth < 1 or not 2 <= states <= 32:
        raise ValueError("require a supported mode, positive depth, and 2..32 states")
    rng = random.Random(18013 + index)
    tables = []
    for _ in range(2):
        table = list(range(states))
        rng.shuffle(table)
        tables.append(tuple(table))
    starts = [rng.randrange(states), rng.randrange(states)]
    ops = [rng.randrange(2) for _ in range(depth)]
    chains = [i % 2 if mode == "interleaved" else 0 for i in range(depth)]
    current, last = starts[:], [None, None]
    inputs, outputs, sources = [], [], []
    for i, (op, chain) in enumerate(zip(ops, chains)):
        inputs.append(current[chain])
        current[chain] = tables[op][current[chain]]
        outputs.append(current[chain])
        sources.append(last[chain])
        last[chain] = i
    # The ordering is shared by all four variants of a problem family.
    rules = [f"{'FG'[op]} maps {s} to {t}" for op, table in enumerate(tables)
             for s, t in enumerate(table)]
    if not sorted_rules:
        rng.shuffle(rules)
    local_step = None
    if mode == "local":
        local_step = index % depth
        inputs, outputs, ops = [inputs[local_step]], [outputs[local_step]], [ops[local_step]]
        chains, sources = [0], [None]
    if mode in ("independent", "local"):
        instructions = [f"step {i + 1}: chain {c + 1} starts at {s} and applies {'FG'[op]}"
                        for i, (c, s, op) in enumerate(zip(chains, inputs, ops))]
        initial = "Each step uses its stated input."
        sources = [None] * len(ops)
    else:
        count = 2 if mode == "interleaved" else 1
        initial = " ".join(f"Chain {c + 1} starts at {starts[c]}." for c in range(count))
        instructions = [f"step {i + 1}: chain {c + 1} applies {'FG'[op]}"
                        for i, (c, op) in enumerate(zip(chains, ops))]
    question = ("Rules: " + "; ".join(rules) + ". " + initial + " "
                + "; ".join(instructions) + ". Report each step and the last result.")
    steps = tuple(f"Step {i + 1}: chain {c + 1} at {s} applies {'FG'[op]} to reach {t}."
                  for i, (c, s, op, t) in enumerate(zip(chains, inputs, ops, outputs)))
    family = f"{VERSION}/{index}/n{states}/d{depth}"
    return StateExample(question, steps, f"Answer: {outputs[-1]}.",
                        f"{family}/{mode}", family, mode, depth, tuple(tables),
                        tuple(ops), tuple(chains), tuple(inputs), tuple(outputs),
                        tuple(sources), local_step)


def iter_state(split="train", limit=None, *, depths=(2, 4, 8, 16), states=8, mode="mixed",
               sorted_rules=False):
    if not depths or any(d < 1 for d in depths):
        raise ValueError("depths must be positive")
    modes = MODES if mode == "mixed" else (mode,)
    count = limit if limit is not None else (12_000 if split == "train" else 256)
    for i in range(count):
        # All variants of one family stay in the same split and share a depth.
        family = i // len(modes)
        yield example(SPLIT_BASE[split] + family, depth=depths[family % len(depths)],
                      states=states, mode=modes[i % len(modes)], sorted_rules=sorted_rules)


def score(example: StateExample, rows: list[str]) -> dict:
    correct, local, source, errors = [], [], [], []
    for i in range(len(example.steps)):
        match = ROW.fullmatch(rows[i].strip()) if i < len(rows) - 1 else None
        if match is None:
            correct.append(False); local.append(False); source.append(False); errors.append("format")
            continue
        step, chain, start, op, end = match.groups()
        step, chain, start, end = map(int, (step, chain, start, end))
        op_idx = "FG".index(op)
        identity = step == i + 1 and chain == example.chains[i] + 1 and op_idx == example.operations[i]
        src = start == example.inputs[i]
        transition = 0 <= start < len(example.tables[0]) and example.tables[op_idx][start] == end
        source.append(src)
        local.append(identity and transition)
        ok = identity and src and transition
        correct.append(ok)
        errors.append(None if ok else "identity" if not identity else "source" if not src else "transition")
    answer = bool(rows) and rows[-1].strip() == example.answer
    full = len(rows) == len(example.steps) + 1 and all(correct) and answer
    return {"full_trace_correct": full, "answer_correct": answer,
            "reference_answer_exact": answer, "row_correct": correct,
            "local_transition_correct": local, "source_correct": source,
            "first_error_step": next((i + 1 for i, ok in enumerate(correct) if not ok), None),
            "row_errors": errors}


def judge(example: StateExample, rows: list[str]) -> bool:
    return score(example, rows)["full_trace_correct"]


def add_arguments(parser):
    parser.add_argument("--states", type=int, default=8, help="state task: alphabet size, 2..32")
    parser.add_argument("--state-mode", choices=("mixed", *MODES), default="mixed")
    parser.add_argument("--sorted-rules", action="store_true",
                        help="state task: list the table in canonical order (positional lookup)")


def task_iterator(args):
    return lambda split, n=None: iter_state(
        split, n, depths=tuple(args.depths or (2, 4, 8, 16)),
        states=args.states, mode=args.state_mode,
        sorted_rules=getattr(args, "sorted_rules", False))
