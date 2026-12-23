from dataclasses import asdict
import json
import sys

import pytest
import torch

from latlm.reasoning_trace_eval import main, render_example
from latlm.pretraining import StructuralTokens
from latlm.state_transition import example


@pytest.fixture
def tokenizer():
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained("tokenizers/tasks", local_files_only=True)


@pytest.fixture
def checkpoints(tmp_path, tokenizer):
    from latlm.ar_baseline import ARConfig, CausalLM
    from latlm.model import LatLMConfig, FrontierCoupledTransformer
    torch.manual_seed(3)
    ar_config = ARConfig(d_model=16, n_heads=2, n_layers=1, d_ff=32)
    ar = CausalLM(len(tokenizer), ar_config)
    ar_path = tmp_path / "ar.pt"
    torch.save({"state_dict": ar.state_dict(), "config": asdict(ar_config),
                "task": {"cols": 64, "context_rows": 3}}, ar_path)
    lat_config = LatLMConfig(vocab_size=len(tokenizer), d_model=16, n_heads=2, n_layers=1, d_ff=32)
    lat = FrontierCoupledTransformer(lat_config)
    lat_path = tmp_path / "lat.pt"
    torch.save({"model": lat.state_dict(), "model_config": asdict(lat_config),
                "experiment_config": {"cols": 64, "context_rows": 3, "row_window": 64,
                                      "drop_void": True, "column_scale": 66,
                                      "row_scale": 0, "coordinate_version": 1}}, lat_path)
    return {"ar": ar_path, "lclm": ar_path, "latlm": lat_path}


def call(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["reasoning_trace_eval", *map(str, args)])
    main()


@pytest.mark.parametrize("task", ["records", "list"])
def test_simple_task_scoring_and_fresh_offset(task):
    from types import SimpleNamespace
    from latlm.reasoning_trace_eval import examples
    from latlm.trace_scoring import score_rows
    args = SimpleNamespace(task=task, split="test", examples=2, depths=[3], example_offset=0)
    original = list(examples(args))
    args.example_offset = 1
    shifted = list(examples(args))
    assert shifted[0] == original[1] and shifted[1] != original[0]
    ex = shifted[0]
    rows = [*ex.steps, ex.answer]
    assert score_rows(ex, rows, task)["full_trace_correct"]
    rows[0] = "invalid"
    result = score_rows(ex, rows, task)
    assert result["answer_correct"] and not result["full_trace_correct"]
    assert result["first_error_step"] == 1


def test_per_item_sampling_is_independent_of_policy_order(checkpoints, tmp_path, monkeypatch):
    base = ["--model", "latlm", "--checkpoint", checkpoints["latlm"], "--task", "state",
            "--device", "cpu", "--examples", "1", "--states", "2", "--depths", "1",
            "--temperature", "1", "--sample-rng", "per_item"]
    outputs = []
    for i, policies in enumerate((["raster"], ["fixed", "raster"])):
        out = tmp_path / f"order{i}.json"
        call(monkeypatch, [*base, "--policies", *policies, "--output", out])
        records = [json.loads(line) for line in out.with_suffix(".records.jsonl").read_text().splitlines()]
        outputs.append(next(r["rows"] for r in records if r["policy"] == "raster"))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("model", ["ar", "lclm", "latlm"])
def test_cpu_decoder_writes_complete_records(model, checkpoints, tmp_path, monkeypatch):
    out = tmp_path / f"{model}.json"
    args = ["--model", model, "--checkpoint", checkpoints[model], "--task", "state",
            "--device", "cpu", "--examples", "1", "--states", "2", "--depths", "1",
            "--state-mode", "chain", "--output", out]
    call(monkeypatch, args)
    result = json.loads(out.read_text())
    record = json.loads(out.with_suffix(".records.jsonl").read_text())
    assert result["item_ids"] == [record["item_id"]]
    assert record["rounds"] > 0 and len(record["reference_rows"]) == 2
    assert "full_trace_correct" in record["metrics"]
    assert out.with_suffix(".manifest.json").exists()


def test_validation_threshold_reused_across_modes(checkpoints, tmp_path, monkeypatch):
    base = ["--model", "latlm", "--checkpoint", checkpoints["latlm"], "--task", "state",
            "--device", "cpu", "--examples", "1", "--states", "2", "--depths", "1"]
    calibration = tmp_path / "calibration.json"
    call(monkeypatch, [*base, "--split", "validation", "--calibrate", "--output", calibration])
    out = tmp_path / "gated.json"
    call(monkeypatch, [*base, "--state-mode", "chain", "--policies", "defer", "--save-schedule",
                       "--threshold-file", calibration, "--output", out])
    record = json.loads(out.with_suffix(".records.jsonl").read_text())
    assert len(record["schedule"]) == record["rounds"]
    assert json.loads(out.read_text())["args"]["threshold"] == json.loads(calibration.read_text())["threshold"]
    saved = json.loads(calibration.read_text())
    assert saved["protocol"]["column_scale"] == 66
    assert saved["protocol"]["row_scale"] == 0
    assert saved["protocol"]["row_window"] == 64
    with pytest.raises(ValueError, match="protocol mismatch"):
        call(monkeypatch, [*base, "--width", "2", "--threshold-file", calibration,
                           "--output", tmp_path / "mismatch.json"])
    for key in ("decoder_version", "column_scale", "row_scale", "row_window"):
        changed = json.loads(calibration.read_text())
        changed["protocol"].pop(key)
        path = tmp_path / f"missing_{key}.json"
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="recalibrate"):
            call(monkeypatch, [*base, "--policies", "defer", "--threshold-file", path,
                               "--output", tmp_path / f"rejected_{key}.json"])


def test_truncated_prompt_is_rejected(tokenizer):
    specials = StructuralTokens.from_tokenizer(tokenizer)
    with pytest.raises(ValueError, match="prompt does not fit"):
        render_example(example(0, depth=16), tokenizer, specials, 16, 1, "token_clauses")


def test_render_matches_training_and_keeps_tokens(tokenizer):
    from latlm.task_layout import render
    specials = StructuralTokens.from_tokenizer(tokenizer)
    ex = example(20, depth=8)
    a = render_example(ex, tokenizer, specials, 64, 9, "token_clauses")
    b = render(ex, tokenizer, specials, cols=64, context_rows=9)
    torch.testing.assert_close(a.targets, b.targets)
    actual = [int(t) for row in a.targets[:9] for t in row if int(t) not in
              {specials.bos, specials.sot, specials.eol, specials.void}]
    assert actual == tokenizer.encode(ex.question, add_special_tokens=False)


def test_training_validation_accepts_valid_branch_with_different_row_length(tokenizer, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from latlm.dial import ROW, iter_dial, judge
    from latlm.lattice import ProductLatticeState
    from latlm.task_layout import render
    from latlm import task_decode
    from latlm.task_finetune import reasoning_accuracy

    specials = StructuralTokens.from_tokenizer(tokenizer)
    # Construct a second valid trace whose branch has a different token length.
    for ex in iter_dial("validation", 200, density=1.0, kind="choice", forks=1):
        previous, steps = None, []
        for ref, (dependent, given, options) in zip(ex.steps, ex.spec):
            match = ROW.fullmatch(ref)
            original = (match[4], int(match[5]))
            verb, delta = next((o for o in options if o != original), original)
            start = previous if dependent else given
            previous = start + (-delta if verb == "gives away" else delta)
            op = "minus" if verb == "gives away" else "plus"
            steps.append(f"Event {match[1]}: from {start}, {match[3]} {verb} {delta} "
                         f"{match[6]}, and {start} {op} {delta} makes {previous}.")
        alt = replace(ex, steps=tuple(steps), answer=f"{match[3]} ends with {previous} {match[6]}.")
        if any(len(tokenizer.encode(a)) < len(tokenizer.encode(b))
               for a, b in zip(ex.steps, alt.steps)):
            break
    else:
        pytest.fail("fixture needs branches with different token lengths")
    assert judge(ex, [*alt.steps, alt.answer])
    packed = render(ex, tokenizer, specials, cols=64, context_rows=9)
    alternative = render(alt, tokenizer, specials, cols=64, context_rows=9)
    state = ProductLatticeState.empty(*packed.targets.shape)
    for r in range(9):
        for c in range(state.cols):
            state.commit([(r, c)], [int(packed.targets[r, c])])
    prefix = (state, None)

    class TraceModel:
        def eval(self):
            return self

        def train(self):
            return self

        def append_committed(self, cache, state, coords, values):
            return cache

        def score_frontier(self, state, cache=None):
            coords = state.frontier()
            logits = torch.full((len(coords), len(tokenizer)), -100.0)
            for i, (r, c) in enumerate(coords):
                logits[i, int(alternative.targets[r, c])] = 100.0
            return SimpleNamespace(coords=coords, logits=logits)

    model = TraceModel()
    monkeypatch.setattr(task_decode, "prefill", lambda *args, **kwargs: prefix)
    forced, _ = task_decode.decode(
        model, prefix, packed, task_decode.structural_mask(packed, specials),
        policy="raster", width=1, threshold=float("inf"))
    assert not judge(ex, task_decode.rows_text(forced, tokenizer, specials, 9))
    assert reasoning_accuracy(model, [(ex, packed)], tokenizer, specials,
                              context_rows=9, judge=judge) == 1.0


@pytest.mark.parametrize("model", ["ar", "lclm", "latlm"])
def test_state_training_checkpoint_roundtrip(model, checkpoints, tmp_path, monkeypatch):
    from latlm import ar_finetune, lclm_finetune, task_finetune
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = tmp_path / f"trained_{model}"
    args = ["train", "--task", "state", "--states", "2", "--depths", "1",
            "--cols", "64", "--context-rows", "3", "--train-examples", "16",
            "--train-steps", "1", "--batch-size", "2", "--log-every", "1",
            "--init-from", str(checkpoints[model]), "--output-dir", str(out)]
    if model == "latlm":
        args += ["--row-window", "64", "--schedules", "row", "column", "diagonal", "random", "lclm"]
    else:
        args += ["--examples", "1"]
    monkeypatch.setattr(sys, "argv", args)
    {"ar": ar_finetune, "lclm": lclm_finetune, "latlm": task_finetune}[model].main()
    checkpoint = torch.load(out / "checkpoint.pt", weights_only=False, map_location="cpu")
    assert checkpoint["step"] == 1
    if model == "latlm":
        assert checkpoint["experiment_config"]["coordinate_version"] == 1
        assert checkpoint["experiment_config"]["column_scale"] == 66
        assert checkpoint["experiment_config"]["row_scale"] == 0
    weights = checkpoint["model" if model == "latlm" else "state_dict"]
    assert all(torch.isfinite(t).all() for t in weights.values())
    call(monkeypatch, ["--model", model, "--checkpoint", out / "checkpoint.pt", "--task", "state",
                       "--device", "cpu", "--examples", "1", "--states", "2", "--depths", "1",
                       "--output", out / "trace.json"])
    assert json.loads((out / "trace.json").read_text())["summary"]
