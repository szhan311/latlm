from latlm.dial import iter_dial, ROW
from latlm.running_state import iter_running
from latlm.trace_scoring import score_rows


def test_running_detects_wrong_middle_with_correct_final_answer():
    for ex in iter_running("test", 12):
        rows = [*ex.steps, ex.answer]
        assert score_rows(ex, rows, "running")["full_trace_correct"]
        rows[0] = rows[0].replace("from ", "from 9", 1)
        result = score_rows(ex, rows, "running")
        assert result["answer_correct"] and not result["full_trace_correct"]
        assert result["first_error_step"] == 1


def test_choice_accepts_alternative_valid_branch_and_tracks_effective_forks():
    changed = 0
    for ex in iter_dial("test", 200, density=0.5, kind="choice"):
        rows, prev = [], None
        for k, (dependent, given, options) in enumerate(ex.spec, 1):
            ref = ROW.fullmatch(ex.steps[k - 1])
            start = prev if dependent else given
            verb, delta = options[0]
            op = "minus" if verb == "gives away" else "plus"
            prev = start + (-delta if verb == "gives away" else delta)
            rows.append(f"Event {k}: from {start}, {ref[3]} {verb} {delta} {ref[6]}, and {start} {op} {delta} makes {prev}.")
        rows.append(f"{ref[3]} ends with {prev} {ref[6]}.")
        result = score_rows(ex, rows, "dial")
        assert result["full_trace_correct"] and result["answer_correct"]
        changed += not result["reference_answer_exact"]
    assert changed > 0


def test_choice_consistency_and_final_answer_are_separate():
    ex = next(iter_dial("test", 1, density=1.0, kind="choice"))
    rows = [*ex.steps, ex.answer]
    rows[1] = "broken intermediate row"
    result = score_rows(ex, rows, "dial")
    assert result["answer_correct"] and not result["full_trace_correct"]
    assert result["first_error_step"] == 2
