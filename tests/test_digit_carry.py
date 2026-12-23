"""Column addition: constant local work, a strictly sequential carry.

The point of the task is that `chain` and `independent` share reference rows
and differ only in whether each incoming carry is stated in the prompt, so a
gap between them isolates the dependency rather than the arithmetic.
"""
import pytest

from latlm.digit_carry import MODES, example, iter_carry, judge, score


def reference(ex):
    return list(ex.steps) + [ex.answer]


@pytest.mark.parametrize("mode", MODES)
def test_reference_trace_scores_perfectly(mode):
    ex = example(3, depth=8, mode=mode)
    result = score(ex, reference(ex))
    assert result["full_trace_correct"] and result["answer_correct"]
    assert all(result["row_correct"]) and result["first_error_step"] is None


def test_chain_and_independent_are_paired():
    chain = example(11, depth=8, mode="chain")
    independent = example(11, depth=8, mode="independent")
    assert chain.steps == independent.steps and chain.answer == independent.answer
    assert chain.carries_in == independent.carries_in
    # only the chain leaves the incoming carries to be produced: the control
    # states one per column, the chain only the single starting carry
    assert independent.question.count("with carry") == len(chain.steps)
    assert chain.question.count("with carry") == 1
    assert chain.source_steps[1] == 0 and independent.source_steps[1] is None


def test_arithmetic_is_single_digit_at_every_depth():
    for depth in (2, 4, 8, 16):
        ex = example(5, depth=depth, mode="chain")
        assert len(ex.steps) == depth
        for (a, b), carry in zip(ex.addends, ex.carries_in):
            assert 0 <= a <= 9 and 0 <= b <= 9 and carry in (0, 1)


def test_a_wrong_incoming_carry_is_a_source_error_not_a_local_one():
    ex = example(11, depth=8, mode="chain")
    row = next(i for i, c in enumerate(ex.carries_in) if c == 1)
    a, b = ex.addends[row]
    rows = reference(ex)
    rows[row] = (f"Column {row + 1}: sum {a} plus {b} plus carry 0 makes {a + b}, "
                 f"write {(a + b) % 10}, carry {(a + b) // 10}.")
    result = score(ex, rows)
    assert result["row_errors"][row] == "source"          # used the wrong carry
    assert result["local_transition_correct"][row]        # but added correctly
    assert result["first_error_step"] == row + 1


def test_malformed_and_truncated_rows_are_caught():
    ex = example(7, depth=4, mode="chain")
    rows = reference(ex)
    rows[0] = "Column 1: nonsense."
    assert score(ex, rows)["row_errors"][0] == "format"
    assert not judge(ex, reference(ex)[:-1])              # missing answer row


def test_interleaved_reports_both_totals_and_alternates_chains():
    ex = example(2, depth=6, mode="interleaved")
    assert set(ex.chains) == {0, 1} and ex.answer.count(";") == 1
    assert judge(ex, reference(ex))


def test_mixed_iterator_covers_every_mode_within_one_family():
    items = list(iter_carry("test", len(MODES)))
    assert [x.mode for x in items] == list(MODES)
    assert len({x.family_id for x in items}) == 1
