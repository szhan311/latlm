"""Column addition: a trivial local operation with a strictly sequential carry.

Each row adds two single digits and an incoming carry, so the local work never
grows; only the dependency chain does. Written as `a + b + carry = s, write d,
carry c`, the carry of column k is produced at the end of row k and needed near
the start of row k+1, which is exactly the token a line-parallel schedule must
commit before the previous line has finished.

Modes mirror `state_transition`: ``chain`` (carries produced), ``independent``
(every incoming carry stated in the prompt, identical reference rows),
``local`` (one column), ``interleaved`` (two additions alternating columns).
Digits are written separately so every value is one token.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import re

from .arith_chain import ArithDataset as CarryDataset

VERSION = "digit-carry-v1"
MODES = ("local", "independent", "chain", "interleaved")
SPLIT_BASE = {"train": 0, "validation": 300_000, "test": 400_000}
ROW = re.compile(
    r"^Column (\d+): sum (\d+) plus (\d+) plus carry (\d+) makes (\d+), "
    r"write (\d+), carry (\d+)\.$")
ANSWER = re.compile(r"^Total: ([\d ]+)\.$")


@dataclass(frozen=True)
class CarryExample:
    question: str
    steps: tuple[str, ...]
    answer: str
    item_id: str
    family_id: str
    mode: str
    depth: int
    sums: tuple[int, ...]        # per row: the two digits
    addends: tuple[tuple[int, int], ...]
    carries_in: tuple[int, ...]
    carries_out: tuple[int, ...]
    digits: tuple[int, ...]
    chains: tuple[int, ...]
    source_steps: tuple[int | None, ...]
    local_step: int | None = None


def _columns(rng, depth, carry_rate):
    """Digit pairs whose carries are produced at roughly `carry_rate`."""
    pairs = []
    for _ in range(depth):
        if rng.random() < carry_rate:      # force a carry out of this column
            a = rng.randint(1, 9)
            b = rng.randint(max(1, 10 - a), 9)
        else:                               # force no carry out
            a = rng.randint(0, 8)
            b = rng.randint(0, max(0, 8 - a))
        pairs.append((a, b))
    return pairs


def example(index: int, *, depth: int, carry_rate: float = 0.6,
            mode: str = "chain") -> CarryExample:
    if mode not in MODES or depth < 1 or not 0.0 <= carry_rate <= 1.0:
        raise ValueError("require a supported mode, positive depth, and a rate in [0, 1]")
    rng = random.Random(29101 + index)
    count = 2 if mode == "interleaved" else 1
    columns = [_columns(rng, depth if count == 1 else (depth + 1) // 2, carry_rate)
               for _ in range(count)]
    chains = [i % count for i in range(depth)]
    seen = [0] * count
    addends, carries_in, carries_out, digits, sources = [], [], [], [], []
    carry, last = [0] * count, [None] * count
    for i, chain in enumerate(chains):
        j = seen[chain]
        if j >= len(columns[chain]):       # an odd depth leaves one chain short
            chains = chains[:i]
            break
        a, b = columns[chain][j]
        seen[chain] += 1
        total = a + b + carry[chain]
        addends.append((a, b)); carries_in.append(carry[chain])
        digits.append(total % 10); carries_out.append(total // 10)
        sources.append(last[chain]); last[chain] = i
        carry[chain] = total // 10
    depth = len(chains)
    local_step = None
    if mode == "local":
        local_step = index % depth
        keep = slice(local_step, local_step + 1)
        addends, carries_in = addends[keep], carries_in[keep]
        carries_out, digits = carries_out[keep], digits[keep]
        chains, sources = [0], [None]
    if mode in ("independent", "local"):
        instructions = [
            f"column {i + 1}: addition {c + 1} adds {a} and {b} with carry {cin}"
            for i, (c, (a, b), cin) in enumerate(zip(chains, addends, carries_in))]
        preamble = "Each column states its incoming carry."
        sources = [None] * len(chains)
    else:
        instructions = [f"column {i + 1}: addition {c + 1} adds {a} and {b}"
                        for i, (c, (a, b)) in enumerate(zip(chains, addends))]
        preamble = " ".join(f"Addition {c + 1} starts with carry 0." for c in range(count))
        # `independent` is the paired control: same rows, every carry supplied.
    question = ("Add column by column. " + preamble + " "
                + "; ".join(instructions) + ". Report each column and the total.")
    steps = tuple(
        f"Column {i + 1}: sum {a} plus {b} plus carry {cin} makes {a + b + cin}, "
        f"write {d}, carry {cout}."
        for i, ((a, b), cin, d, cout) in enumerate(zip(addends, carries_in, digits, carries_out)))
    # Each addition's total reads most significant first: its last column's
    # carry, then that addition's written digits in reverse column order.
    totals = []
    for c in range(count if mode not in ("independent", "local") else 1):
        own = [i for i, ch in enumerate(chains) if ch == c]
        if not own:
            continue
        totals.append(" ".join(map(str, ([carries_out[own[-1]]] if carries_out[own[-1]] else [])
                                   + [digits[i] for i in reversed(own)])))
    total = "; ".join(totals)
    family = f"{VERSION}/{index}/d{depth}/r{carry_rate:g}"
    return CarryExample(question, steps, "Total: " + total + ".",
                        f"{family}/{mode}", family, mode, depth,
                        tuple(a + b for a, b in addends), tuple(addends),
                        tuple(carries_in), tuple(carries_out), tuple(digits),
                        tuple(chains), tuple(sources), local_step)


def iter_carry(split="train", limit=None, *, depths=(2, 4, 8, 16),
               carry_rate=0.6, mode="mixed"):
    if not depths or any(d < 1 for d in depths):
        raise ValueError("depths must be positive")
    modes = MODES if mode == "mixed" else (mode,)
    count = limit if limit is not None else (12_000 if split == "train" else 256)
    for i in range(count):
        family = i // len(modes)
        yield example(SPLIT_BASE[split] + family, depth=depths[family % len(depths)],
                      carry_rate=carry_rate, mode=modes[i % len(modes)])


def score(example: CarryExample, rows: list[str]) -> dict:
    correct, local, source, errors = [], [], [], []
    for i in range(len(example.steps)):
        match = ROW.fullmatch(rows[i].strip()) if i < len(rows) - 1 else None
        if match is None:
            correct.append(False); local.append(False); source.append(False)
            errors.append("format"); continue
        col, a, b, cin, total, digit, cout = (int(v) for v in match.groups())
        ref_a, ref_b = example.addends[i]
        identity = col == i + 1 and (a, b) == (ref_a, ref_b)
        src = cin == example.carries_in[i]
        # the column's own arithmetic, judged on the carry the row itself states
        transition = total == a + b + cin and digit == total % 10 and cout == total // 10
        source.append(src); local.append(identity and transition)
        ok = identity and src and transition
        correct.append(ok)
        errors.append(None if ok else "identity" if not identity
                      else "source" if not src else "transition")
    answer = bool(rows) and rows[-1].strip() == example.answer
    full = len(rows) == len(example.steps) + 1 and all(correct) and answer
    return {"full_trace_correct": full, "answer_correct": answer,
            "reference_answer_exact": answer, "row_correct": correct,
            "local_transition_correct": local, "source_correct": source,
            "first_error_step": next((i + 1 for i, ok in enumerate(correct) if not ok), None),
            "row_errors": errors}


def judge(example: CarryExample, rows: list[str]) -> bool:
    return score(example, rows)["full_trace_correct"]


def add_arguments(parser):
    parser.add_argument("--carry-rate", type=float, default=0.6,
                        help="carry task: fraction of columns that carry out")


def task_iterator(args):
    return lambda split, n=None: iter_carry(
        split, n, depths=tuple(args.depths or (2, 4, 8, 16)),
        carry_rate=getattr(args, "carry_rate", 0.6),
        mode=getattr(args, "state_mode", "mixed"))
