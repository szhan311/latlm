"""Full-trace diagnostics alongside the historical final-answer metric."""
from __future__ import annotations

import re

RUN_ROW = re.compile(
    r"^(Event|Pair) (\d+): from (\d+), (\w+) (finds|gives away|adds) (\d+) "
    r"(\w+), and (\d+) (plus|minus) (\d+) makes (\d+)\.$")


def score_rows(example, rows, task):
    if task in ("records", "list"):
        from .records import judge as records_judge
        from .list_batch import judge as list_judge, ROW
        correct = []
        for i, reference in enumerate(example.steps):
            text = rows[i].strip() if i < len(rows) - 1 else ""
            if task == "records":
                ok = text == reference
            else:
                match = ROW.fullmatch(text)
                a, b = example.pairs[i]
                ok = bool(match and tuple(map(int, match.groups())) == (i + 1, a, b, max(a, b), a, b, a + b))
            correct.append(ok)
        answer = bool(rows) and rows[-1].strip() == example.answer
        return {"full_trace_correct": (records_judge if task == "records" else list_judge)(example, rows),
                "answer_correct": answer, "reference_answer_exact": answer,
                "row_correct": correct, "source_correct": [], "local_transition_correct": [],
                "first_error_step": next((i + 1 for i, ok in enumerate(correct) if not ok), None),
                "row_errors": [None if ok else "row_mismatch" for ok in correct]}
    if task == "arith" and getattr(example, "spec", ()):
        from .arith_chain import judge_mixed
        return judge_mixed(example, rows)  # mixed chains with free-choice rows
    if task == "arith":
        # Modular chains: rows are deterministic ("u2 = u1 + c = 0"), so a row
        # is right iff it matches the reference exactly; the answer row likewise.
        # Operands are named, not restated, so source/local are not separable.
        correct = [i < len(rows) - 1 and rows[i].strip() == reference for i, reference in enumerate(example.steps)]
        answer = bool(rows) and rows[-1].strip() == example.answer
        full = len(rows) == len(example.steps) + 1 and all(correct) and answer
        return {"full_trace_correct": full, "answer_correct": answer, "reference_answer_exact": answer,
                "row_correct": correct, "source_correct": [], "local_transition_correct": [],
                "first_error_step": next((i + 1 for i, ok in enumerate(correct) if not ok), None),
                "row_errors": [None if ok else "row_mismatch" for ok in correct]}
    if task == "state":
        from .state_transition import score
        return score(example, rows)
    if task == "carry":
        from .digit_carry import score
        return score(example, rows)
    if task not in ("running", "dial"):
        raise ValueError(f"no full-trace scorer for {task}")
    correct, transitions, sources, errors = [], [], [], []
    previous = None
    for i, reference in enumerate(example.steps):
        ref = RUN_ROW.fullmatch(reference)
        if ref is None:
            raise ValueError(f"unsupported reference row: {reference}")
        pred = RUN_ROW.fullmatch(rows[i].strip()) if i < len(rows) - 1 else None
        if task == "dial":
            dependent, given, options = example.spec[i]
            expected = previous if dependent else given
        else:
            expected = int(ref[3])
            options = ((ref[5], int(ref[6])),)
        if pred is None:
            correct.append(False); transitions.append(False); sources.append(False)
            errors.append("format"); previous = None
            continue
        start, delta, restated, delta2, result = map(int, (pred[3], pred[6], pred[8], pred[10], pred[11]))
        verb, op = pred[5], pred[9]
        identity = (pred[1], pred[2], pred[4], pred[7]) == (ref[1], ref[2], ref[4], ref[7])
        event = (verb, delta) in options
        transition = (restated == start and delta2 == delta
                      and op == ("minus" if verb == "gives away" else "plus")
                      and result == start + (-delta if verb == "gives away" else delta))
        source = expected is not None and start == expected
        ok = identity and event and source and transition
        correct.append(ok); transitions.append(identity and event and transition); sources.append(source)
        errors.append(None if ok else "identity" if not identity else "event" if not event
                      else "source" if not source else "transition")
        previous = result
    reference_exact = bool(rows) and rows[-1].strip() == example.answer.strip()
    if task == "dial":
        from .dial import ANSWER, judge
        reachable = {None}
        for dependent, given, options in example.spec:
            reachable = {(v if dependent else given) + (-d if verb == "gives away" else d)
                         for v in reachable for verb, d in options}
        match = ANSWER.fullmatch(rows[-1].strip()) if rows else None
        ref_answer = ANSWER.fullmatch(example.answer)
        answer_ok = bool(match and match[1] == ref_answer[1] and match[3] == ref_answer[3]
                         and int(match[2]) in reachable)
        full = len(rows) == len(example.steps) + 1 and all(correct) and answer_ok and judge(example, rows)
    else:
        answer_ok = reference_exact
        full = len(rows) == len(example.steps) + 1 and all(correct) and answer_ok
    result = {"full_trace_correct": bool(full), "answer_correct": answer_ok,
              "reference_answer_exact": reference_exact, "row_correct": correct,
              "local_transition_correct": transitions, "source_correct": sources,
              "first_error_step": next((i + 1 for i, ok in enumerate(correct) if not ok), None),
              "row_errors": errors}
    if task == "dial":
        forks = [i for i, s in enumerate(example.spec) if len(s[2]) > 1]
        successors = 0
        if forks:
            for dependent, _, _ in example.spec[forks[0] + 1:]:
                if not dependent:
                    break
                successors += 1
        result.update(forks=len(forks), fork_step=None if not forks else forks[0] + 1,
                      dependent_successors=successors)
    return result
