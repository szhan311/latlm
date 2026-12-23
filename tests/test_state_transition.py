from collections import Counter
import re

import pytest

from latlm.state_transition import MODES, example, iter_state, judge, score


def test_prompt_alone_reconstructs_every_reference():
    # Independent parser/interpreter: do not use stored latent fields to solve.
    for ex in iter_state("test", 128):
        maps = {(op, int(a)): int(b) for op, a, b in re.findall(r"([FG]) maps (\d+) to (\d+)", ex.question)}
        current = {int(c): int(s) for c, s in re.findall(r"Chain (\d+) starts at (\d+)\.", ex.question)}
        rows = []
        for k, c, start, op in re.findall(r"step (\d+): chain (\d+)(?: starts at (\d+) and)? applies ([FG])", ex.question):
            k, c = int(k), int(c)
            source = int(start) if start else current[c]
            dest = maps[op, source]
            rows.append(f"Step {k}: chain {c} at {source} applies {op} to reach {dest}.")
            current[c] = dest
        assert tuple(rows) == ex.steps
        assert judge(ex, [*rows, f"Answer: {dest}."])


def test_paired_controls_preserve_operations_and_targets():
    for index in range(20):
        chain = example(index, depth=8)
        independent = example(index, depth=8, mode="independent")
        local = example(index, depth=8, mode="local")
        assert chain.steps == independent.steps
        assert chain.answer == independent.answer
        assert chain.tables == independent.tables == local.tables
        j = local.local_step
        assert (local.operations[0], local.inputs[0], local.outputs[0]) == (
            chain.operations[j], chain.inputs[j], chain.outputs[j])


def test_split_ids_and_mode_depth_balance():
    rows = list(iter_state("train", 64))
    assert Counter((e.mode, e.depth) for e in rows) == {
        (m, d): 4 for m in MODES for d in (2, 4, 8, 16)}
    assert len({e.item_id for e in rows}) == len(rows)
    assert not {e.family_id for e in rows} & {e.family_id for e in iter_state("test", 64)}
    assert rows == list(iter_state("train", 64))


def test_judge_catches_wrong_trace_even_with_correct_answer():
    ex = example(17, depth=4)
    rows = [*ex.steps, ex.answer]
    wrong = (ex.inputs[0] + 1) % 8
    rows[0] = f"Step 1: chain 1 at {wrong} applies {'FG'[ex.operations[0]]} to reach {ex.tables[ex.operations[0]][wrong]}."
    result = score(ex, rows)
    assert result["answer_correct"] and not result["full_trace_correct"]
    assert result["local_transition_correct"][0] and not result["source_correct"][0]
    assert result["first_error_step"] == 1
    assert not judge(ex, [*ex.steps[:-1], ex.answer])
    assert not judge(ex, [*ex.steps, ex.steps[-1], ex.answer])


@pytest.mark.parametrize("states,depth", [(1, 4), (33, 4), (8, 0)])
def test_invalid_size_rejected(states, depth):
    with pytest.raises(ValueError):
        example(0, states=states, depth=depth)
