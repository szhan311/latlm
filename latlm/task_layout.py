"""Render prompts and solution rows on a shared lattice."""
from __future__ import annotations

from typing import Protocol

from .lattice import PackedLattice, pack_token_lines
from .pretraining import StructuralTokens


class TaskExample(Protocol):
    question: str
    steps: tuple[str, ...]
    answer: str


def render(
    example: TaskExample,
    tokenizer,
    specials: StructuralTokens,
    *,
    cols: int,
    context_rows: int,
    supervise_rules: bool = False,
) -> PackedLattice | None:
    """Rules wrapped across `context_rows`, then one row per deduction step.

    Returns None when the rules do not fit, rather than truncating them: a
    dropped premise silently changes the answer.
    """

    body = cols - 2  # each row keeps an anchor cell and an end-of-line cell
    rule_ids = tokenizer.encode(example.question, add_special_tokens=False)
    if len(rule_ids) > body * context_rows:
        return None
    rules = wrap_clauses(example.question, tokenizer, body)
    if len(rules) > context_rows:  # clause packing needs more rows than allowed: hard wrap
        rules = [rule_ids[i : i + body] for i in range(0, len(rule_ids), body)]
    rules += [[]] * (context_rows - len(rules))

    steps = [
        tokenizer.encode(text, add_special_tokens=False)[:body]
        for text in (*example.steps, example.answer)
    ]
    packed = pack_token_lines(
        [*rules, *steps],
        bos_token_id=specials.bos,
        sot_token_id=specials.sot,
        eol_token_id=specials.eol,
        void_token_id=specials.void,
    )
    if not supervise_rules:
        # Predicting the rules, rather than only conditioning on them, is what
        # forces the model to encode them; with loss on the deduction rows
        # alone it can fit their phrasing without ever reading a rule.
        packed.content_mask[:context_rows] = False
    return packed



def wrap_clauses(text: str, tokenizer, body: int) -> list[list[int]]:
    """Token rows of at most `body` tokens that break only at clause
    boundaries ("; " or a sentence end), so a number is never split from its
    clause across two prompt rows.

    The rows are slices of the prompt's own token ids: re-encoding each clause
    would change the tokens at a row start (" u2" becomes "u", "2"), which
    costs accuracy on dense symbolic prompts. A clause longer than `body`, or
    a tokenizer without offsets, falls back to a hard wrap.
    """
    import re

    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= body:
        return [ids]
    hard = [ids[i : i + body] for i in range(0, len(ids), body)]
    try:
        offsets = tokenizer(text, add_special_tokens=False,
                            return_offsets_mapping=True)["offset_mapping"]
    except Exception:
        return hard
    if len(offsets) != len(ids):
        return hard
    ends = {m.end() for m in re.finditer(r"[;.!?](?=\s|$)", text)}
    breaks = {i for i, (_, end) in enumerate(offsets) if end in ends}
    rows, start = [], 0
    while start < len(ids):
        if start + body >= len(ids):
            rows.append(ids[start:])
            break
        cut = max((i + 1 for i in breaks if start < i + 1 <= start + body), default=None)
        if cut is None:  # a clause longer than one row: hard-wrap this row
            cut = start + body
        rows.append(ids[start:cut])
        start = cut
    return rows
