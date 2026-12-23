"""Prompt rows break only at clause boundaries, and are slices of the
prompt's own token ids: a hard wrap split a number from its clause (the list
task lost 13 points), and re-encoding a clause changes the tokens at a row
start (which cost the symbolic arithmetic task its fine-tune)."""
from latlm.task_layout import wrap_clauses


class Tok:
    """Character-level stand-in with the offsets a fast tokenizer returns."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_short_prompt_is_one_row():
    assert wrap_clauses("abc.", Tok(), 10) == [[ord(c) for c in "abc."]]


def test_breaks_at_clause_boundaries_and_preserves_tokens():
    text = "a 1; b 22; c 333; d 4444."
    rows = wrap_clauses(text, Tok(), 12)
    assert [t for r in rows for t in r] == Tok().encode(text)  # exact ids, only split
    assert all(len(r) <= 12 for r in rows)
    assert all(chr(r[-1]) in ";." for r in rows)  # every row ends a clause


def test_clause_longer_than_a_row_is_hard_wrapped():
    text = "x" * 30 + "."
    rows = wrap_clauses(text, Tok(), 8)
    assert sum(len(r) for r in rows) == 31 and max(len(r) for r in rows) == 8


def test_falls_back_when_the_tokenizer_has_no_offsets():
    class Plain:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

    text = "a 1; b 2; c 3."
    rows = wrap_clauses(text, Plain(), 6)
    assert [t for r in rows for t in r] == Plain().encode(text)
