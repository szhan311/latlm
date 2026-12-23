"""Re-evaluate existing checkpoints with saved outputs and full-trace metrics.

The same interface serves AR, native LCLM, and LatLM. Frozen validation
thresholds can be reused across state-task modes/depths. Timing here measures
the reference Python decoders, not optimized matched-quality serving latency.
"""
from __future__ import annotations

import argparse
import copy
from itertools import islice
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch

from .pretraining import StructuralTokens
from .task_layout import wrap_clauses
from .lattice import pack_token_lines
from .stage1 import Stage1ExperimentConfig, _load_tokenizer
from .trace_scoring import score_rows


def render_example(example, tokenizer, specials, cols, context_rows, prompt_wrap):
    body = cols - 2
    ids = tokenizer.encode(example.question, add_special_tokens=False)
    if prompt_wrap == "hard":
        prompt = [ids[i:i + body] for i in range(0, len(ids), body)]
    else:
        prompt = wrap_clauses(example.question, tokenizer, body)
        if len(prompt) > context_rows:
            prompt = [ids[i:i + body] for i in range(0, len(ids), body)]
    if len(prompt) > context_rows:
        raise ValueError(f"prompt does not fit {context_rows}x{body}; no test items are silently dropped")
    solution = [tokenizer.encode(s, add_special_tokens=False) for s in (*example.steps, example.answer)]
    if any(len(row) > body for row in solution):
        raise ValueError("solution row exceeds --cols; refusing reference truncation")
    packed = pack_token_lines(prompt + [[]] * (context_rows - len(prompt)) + solution,
                              bos_token_id=specials.bos, sot_token_id=specials.sot,
                              eol_token_id=specials.eol, void_token_id=specials.void)
    packed.content_mask[:context_rows] = False
    return packed


def examples(args):
    offset = getattr(args, "example_offset", 0)
    expanded = copy.copy(args)
    expanded.examples += offset
    return islice(_examples(expanded), offset, None)


def _examples(args):
    depths = tuple(args.depths) if args.depths else None
    if args.task in ("records", "list"):
        from .records import iter_records
        from .list_batch import iter_list
        iterator = iter_records if args.task == "records" else iter_list
        return iterator(args.split, args.examples, depths=depths or (3, 4, 5, 6, 7, 8))
    if args.task == "arith":
        from .arith_chain import iter_arith
        return iter_arith(args.split, args.examples, dependent=args.arith_mode == "dependent",
                          depths=depths or (3, 4, 5, 6, 7, 8),
                          mode="mixed" if args.arith_mode == "mixed" else None,
                          dep=getattr(args, "arith_dep", 0.6),  # older result files predate --arith-dep
                          choice=getattr(args, "arith_choice", 0.0))
    if args.task == "state":
        from .state_transition import task_iterator
        return task_iterator(args)(args.split, args.examples)
    if args.task == "carry":
        from .digit_carry import task_iterator
        return task_iterator(args)(args.split, args.examples)
    if args.task == "running":
        from .running_state import iter_running
        return iter_running(args.split, args.examples, dependent=args.running_mode == "dependent",
                            depths=depths or (3, 4, 5, 6, 7, 8),
                            value_limit=args.value_limit, max_delta=args.max_delta)
    from .dial import iter_dial
    return iter_dial(args.split, args.examples, density=args.density, kind=args.kind,
                     depths=depths or (3, 4, 5, 6, 7, 8), forks=tuple(args.forks))


def dependency_waits(task, ex, packed, tokenizer, specials, context_rows):
    """The task's dependency edges for the oracle policy: {(row, col): [source
    rows]} -- the cell at (row, col) needs a value written in each source row
    and is released once those rows have ended. Columns are read off the
    reference rendering, so they hold as long as the model's own row keeps the
    template up to that cell."""
    waits = {}
    n_steps = len(ex.steps)
    tokens_of = lambda row: [tokenizer.decode([int(t)]).strip() for t in packed.targets[row]]  # noqa: E731
    if task == "dial":
        from .dial import dependency_prefix
        for row, col in dependency_prefix(ex, packed, tokenizer, specials).items():
            waits[(row, col)] = [row - 1]
    elif task == "state":
        for k in range(1, n_steps + 1):  # row 0 reads its input from the prompt
            row = context_rows + k
            toks = tokens_of(row)
            start = toks.index("at") if k < n_steps and "at" in toks else 0  # answer row: its first digit
            col = next((c for c in range(start + 1, len(toks)) if toks[c].isdigit()), None)
            if col is not None:
                waits[(row, col)] = [row - 1]
    elif task == "arith":
        digits = lambda toks: [c for c, t in enumerate(toks) if t.isdigit()]  # noqa: E731
        for k, step in enumerate(ex.steps):
            row = context_rows + k
            toks = tokens_of(row)
            operand = step.split(" = ")[1].split(" + ")[0]
            if "[" in step:  # restating row: the bracketed digit
                start = toks.index("[") if "[" in toks else 0
                col = next((c for c in range(start + 1, len(toks)) if toks[c].isdigit()), None)
            elif operand.startswith("u"):  # dependent row: the result digit
                col = digits(toks)[-1] if digits(toks) else None
            else:
                col = None
            if col is not None:
                waits[(row, col)] = [row - 1]
        row = context_rows + n_steps  # the answer row reads the rows it names
        toks = tokens_of(row)
        names = [n for n in ex.answer.split(" = ")[1].split(" + ") if n.startswith("u")]
        if names and digits(toks):
            waits[(row, digits(toks)[-1])] = [context_rows + int(n[1:]) - 1 for n in names]
    else:
        raise ValueError(f"no dependency map for the oracle policy on task {task}")
    return waits


def file_id(path):
    path = Path(path)
    stat = path.stat()
    return {"path": path.name if path.is_absolute() else str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["policy"]].append(row)
    out = {}
    for policy, rows in groups.items():
        def metrics(items):
            n = len(items)
            result = {"problems": n}
            for key in ("answer_correct", "full_trace_correct", "reference_answer_exact"):
                result[key] = sum(r["metrics"][key] for r in items) / n
            for key in ("row_correct", "source_correct", "local_transition_correct"):
                vals = [v for r in items for v in r["metrics"][key]]
                result[key] = sum(vals) / len(vals) if vals else None
            result["mean_rounds"] = sum(r["rounds"] for r in items) / n
            result["mean_seconds"] = sum(r["seconds"] for r in items) / n
            return result
        by_group = defaultdict(list)
        for row in rows:
            by_group[f"{row['mode']}/depth{row['depth']}"].append(row)
        out[policy] = {**metrics(rows), "by_mode_depth": {k: metrics(v) for k, v in by_group.items()}}
        if any("dependent_successors" in r["metrics"] for r in rows):
            out[policy]["by_choice_successor"] = {
                str(flag): metrics(subset) for flag in (False, True)
                if (subset := [r for r in rows if (r["metrics"]["dependent_successors"] > 0) == flag])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("ar", "lclm", "latlm"), required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", choices=("running", "dial", "state", "carry", "records", "list", "arith"), required=True)
    p.add_argument("--arith-dep", type=float, default=0.6, help="mixed chains: probability that a row needs the previous result")
    p.add_argument("--arith-choice", type=float, default=0.0, help="mixed chains: probability that an independent row is a free choice")
    p.add_argument("--arith-mode", choices=("dependent", "independent", "mixed"), default="dependent",
                   help="modular chains: whether each row's operands are earlier rows' results or prompt values")
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer-name", default="tokenizers/tasks")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--examples", type=int, default=32)
    p.add_argument("--example-offset", type=int, default=0)
    p.add_argument("--sample-rng", choices=("stream", "per_item"), default="stream")
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--depths", type=int, nargs="+")
    p.add_argument("--cols", type=int)
    p.add_argument("--context-rows", type=int)
    p.add_argument("--prompt-wrap", choices=("hard", "token_clauses"), default="token_clauses")
    p.add_argument("--running-mode", choices=("dependent", "independent"), default="dependent")
    p.add_argument("--value-limit", type=int, default=30)
    p.add_argument("--max-delta", type=int, default=6)
    p.add_argument("--density", type=float, default=0.5)
    p.add_argument("--kind", choices=("computable", "choice"), default="choice")
    p.add_argument("--forks", type=int, nargs="+", default=[1], help="dial choice: unreadable branch points per problem")
    p.add_argument("--policies", nargs="+", choices=("raster", "fixed", "fixed_tail", "defer", "random", "counts", "oracle", "stagger"), default=["raster"])
    p.add_argument("--stagger", type=int, default=4, help="stagger policy: a row commits column c once the row above has committed column c+s or ended")
    p.add_argument("--random-veto-rate", type=float, default=None,
                   help="control for the `random` policy: veto each frontier cell w.p. p, independent of "
                        "its entropy, so waiting-at-random can be compared with waiting-on-information at matched rounds")
    p.add_argument("--counts-file", type=str, default=None,
                   help="control for the `counts` policy: a gate run's .records.jsonl with saved schedules; "
                        "commit the same number of cells per round on each problem, row-major first")
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--reference-rows", action="store_true", help="LatLM: supply reference row endings (default: own EOL)")
    p.add_argument("--threshold", type=float)
    p.add_argument("--threshold-file", help="frozen output of --calibrate on this checkpoint")
    p.add_argument("--calibrate", action="store_true", help="write a validation-only entropy threshold, without test evaluation")
    p.add_argument("--quantile", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; above 0 samples, which is the only way a consistency task cannot be passed by convention")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--save-schedule", action="store_true", help="save per-round candidates, entropies, and commits")
    from .state_transition import add_arguments
    add_arguments(p)
    from .digit_carry import add_arguments as add_carry_arguments
    add_carry_arguments(p)
    args = p.parse_args()
    if args.example_offset < 0 or args.examples < 1 or args.width < 1 or not 0 <= args.quantile <= 1:
        p.error("examples/width must be positive and quantile in [0,1]")
    if args.calibrate and (args.split != "validation" or args.model != "latlm"):
        p.error("--calibrate requires --model latlm --split validation")
    if "random" in args.policies and not (args.random_veto_rate is not None and 0 <= args.random_veto_rate <= 1):
        p.error("the `random` policy needs --random-veto-rate in [0, 1]")
    if "counts" in args.policies and not args.counts_file:
        p.error("the `counts` policy needs --counts-file")
    reference_counts = {}
    if args.counts_file:
        for line in Path(args.counts_file).read_text().splitlines():
            rec = json.loads(line)
            if "schedule" in rec:
                reference_counts[rec["item_id"]] = [len(ev["selected"]) for ev in rec["schedule"]]
    if args.threshold is not None and args.threshold_file:
        p.error("choose --threshold or --threshold-file")
    if args.model != "latlm" and (args.calibrate or args.threshold_file or args.threshold is not None):
        p.error("calibration and thresholds are for LatLM")
    if args.model == "latlm" and "defer" in args.policies and not args.calibrate and args.threshold is None and not args.threshold_file:
        p.error("defer requires a frozen --threshold-file or explicit --threshold")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to silently evaluate 482M on CPU")
    device = torch.device(args.device)
    tokenizer = _load_tokenizer(Stage1ExperimentConfig(tokenizer_name=args.tokenizer_name, local_files_only=True))
    specials = StructuralTokens.from_tokenizer(tokenizer)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    settings = ck.get("experiment_config", {}) if args.model == "latlm" else ck.get("task", {})
    cols, context_rows = args.cols or settings.get("cols", 64), args.context_rows or settings.get("context_rows", 9)
    if args.model == "latlm":
        from .model import FrontierCoupledTransformer
        from .task_decode import prefill, decode, structural_mask, rows_text
        model = FrontierCoupledTransformer.from_checkpoint(ck, specials, device, row_window=settings.get("row_window", 6))
        vocab = ck["model_config"]["vocab_size"]
    else:
        from .ar_baseline import CausalLM
        vocab = ck["state_dict"]["embed.weight"].shape[0]
        model = CausalLM.from_checkpoint(ck, vocab, device)
    if len(tokenizer) != vocab:
        raise ValueError("checkpoint/tokenizer vocabulary mismatch")
    del ck
    model.eval()
    checkpoint_id = file_id(args.checkpoint)
    protocol = {"width": args.width, "cols": cols, "context_rows": context_rows,
                "prompt_wrap": args.prompt_wrap, "reference_rows": args.reference_rows,
                "tokenizer": file_id(Path(args.tokenizer_name) / "tokenizer.json")}
    protocol["decoder_version"] = "task_decode_v2"
    if args.model == "latlm":
        protocol.update(column_scale=model.column_scale, row_scale=model.row_scale,
                        row_window=model.row_window)
    generator = None
    if args.temperature > 0:
        # Recorded only when sampling is on, so a greedy protocol hashes as it
        # did before sampling existed and frozen thresholds stay valid.
        protocol |= {"temperature": args.temperature, "top_p": args.top_p,
                     "sample_seed": args.sample_seed}
        if args.sample_rng == "per_item":
            protocol.pop("sample_seed")
            protocol["sample_rng"] = "per_item_v1"
        generator = torch.Generator(device=device).manual_seed(args.sample_seed)
    if args.threshold_file:
        calibration = json.loads(Path(args.threshold_file).read_text())
        if calibration["checkpoint"] != checkpoint_id or calibration["protocol"] != protocol:
            raise ValueError("threshold checkpoint/layout/decoding protocol mismatch; recalibrate with this decoder")
        if calibration["args"]["split"] != "validation" or not calibration["args"]["calibrate"]:
            raise ValueError("threshold file is not a validation calibration")
        if calibration["args"]["task"] != args.task:
            raise ValueError("threshold task mismatch")
        args.threshold = calibration["threshold"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.with_suffix(".records.jsonl").exists():
        raise FileExistsError(f"refusing to overwrite {output} or its records")
    source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ("state_transition.py", "digit_carry.py", "trace_scoring.py", "reasoning_trace_eval.py",
                                  "task_decode.py", "task_layout.py", "running_state.py", "dial.py", "records.py", "list_batch.py", "arith_chain.py",
                                  "ar_finetune.py", "lclm_finetune.py", "model.py", "data.py", "lclm_layout.py")}
    manifest = {"args": vars(args), "checkpoint": checkpoint_id, "protocol": protocol,
                "source_sha256": source_hashes, "torch": torch.__version__,
                "timing_note": "reference Python decoder including prefill; not optimized serving latency"}
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    records, seen, item_ids = [], [], []
    with output.with_suffix(".records.jsonl").open("w") as stream:
        for index, ex in enumerate(examples(args)):
            packed = render_example(ex, tokenizer, specials, cols, context_rows, args.prompt_wrap)
            if args.task in ("state", "carry") and args.model == "latlm" and model.row_window is not None and model.row_window < packed.targets.shape[0]:
                raise ValueError("row_window hides some prompt rows from the solution")
            item_id = getattr(ex, "item_id", f"{args.task}/{args.split}/{index + args.example_offset}/" + hashlib.sha256(ex.question.encode()).hexdigest()[:16])
            item_ids.append(item_id)
            if args.model == "latlm":
                synchronize(device); start = time.perf_counter()
                prefix = prefill(model, packed, context_rows, row_window=model.row_window)
                synchronize(device); prefill_seconds = time.perf_counter() - start
                policies = ["fixed"] if args.calibrate else args.policies
            else:
                policies = ["native"]
            for policy in policies:
                if args.temperature > 0 and args.sample_rng == "per_item":
                    seed = int.from_bytes(hashlib.sha256(f"{args.sample_seed}/{item_id}".encode()).digest()[:8], "big")
                    generator = torch.Generator(device=device).manual_seed(seed)
                schedule = [] if args.save_schedule else None
                stats = {"cells": 0, "fallback_rounds": 0}
                def observe(event, stats=stats, schedule=schedule, policy=policy):
                    stats["cells"] += len(event["selected"])
                    # A fallback round is one in which no candidate passed the
                    # gate and the first row-major cell was committed anyway.
                    if policy in ("defer", "random") and min(event["signal"]) > (0.5 if policy == "random" else args.threshold):
                        stats["fallback_rounds"] += 1
                    if schedule is not None:
                        schedule.append(event)
                synchronize(device); start = time.perf_counter()
                if args.model == "latlm":
                    # `random` is the matched-rate control from task_decode: the same
                    # deferral path as the gate, but the veto is a coin flip per cell
                    # instead of the cell's entropy. Seeded per item so a rerun on the
                    # same problem draws the same coins regardless of policy order.
                    scorer = None
                    if policy == "random":
                        coin = torch.Generator().manual_seed(int.from_bytes(
                            hashlib.sha256(f"random-veto/{item_id}".encode()).digest()[:8], "big"))
                        rate = args.random_veto_rate
                        scorer = lambda logits, n, coords, g=coin, r=rate: (torch.rand(n, generator=g) < r).float().to(logits.device)  # noqa: E731
                    waits = dependency_waits(args.task, ex, packed, tokenizer, specials, context_rows) if policy == "oracle" else None
                    state, rounds = decode(model, prefix, packed, structural_mask(packed, specials),
                                           policy="defer" if policy == "random" else policy,
                                           blocked=(lambda coord, ended, w=waits: tuple(coord) in w and not all(ended[src] for src in w[tuple(coord)])) if waits is not None else None,
                                           stagger=(args.stagger, context_rows) if policy == "stagger" else None,
                                           width=1 if policy == "raster" else args.width,
                                           threshold=(0.5 if policy == "random" else
                                                      args.threshold if policy == "defer" else float("inf")),
                                           scorer=scorer,
                                           collect=seen if args.calibrate else None,
                                           free_rows=not args.reference_rows, specials=specials,
                                           temperature=args.temperature, top_p=args.top_p,
                                           generator=generator,
                                           observer=observe,
                                           counts=reference_counts.get(item_id) if policy == "counts" else None)
                    rows = rows_text(state, tokenizer, specials, context_rows)
                elif args.model == "ar":
                    from .ar_finetune import flatten, generate, decode_rows
                    tokens, _, prompt_len = flatten(packed, specials, context_rows)
                    gen = generate(model, tokens[:prompt_len], len(ex.steps) + 1, specials, device,
                                   max_tokens=(len(ex.steps) + 1) * cols,
                                   temperature=args.temperature, top_p=args.top_p, generator=generator)
                    rows, rounds = decode_rows(gen, tokenizer, specials), len(gen)
                else:
                    from .lclm_finetune import groups, generate
                    prompt, middle, _ = groups(packed, specials, context_rows)
                    lines, tail, rounds = generate(model, prompt, len(middle), specials, device, cols,
                                                   temperature=args.temperature, top_p=args.top_p,
                                                   generator=generator)
                    rows = [tokenizer.decode(line).strip() for line in [*lines, tail]]
                synchronize(device)
                elapsed = time.perf_counter() - start + (prefill_seconds if args.model == "latlm" else 0)
                row = {"item_id": item_id, "family_id": getattr(ex, "family_id", item_id),
                       "policy": policy, "mode": getattr(ex, "mode", args.running_mode if args.task == "running" else args.kind),
                       "depth": getattr(ex, "depth", len(ex.steps)), "question": ex.question,
                       "reference_rows": [*ex.steps, ex.answer], "rows": rows,
                       "rounds": rounds, "seconds": elapsed, "metrics": score_rows(ex, rows, args.task)}
                if args.model == "latlm":
                    row.update(stats)
                if schedule is not None:
                    row["schedule"] = schedule
                stream.write(json.dumps(row) + "\n"); stream.flush()
                records.append(row)
            print(json.dumps({"completed": index + 1, "item_id": item_id}), flush=True)
    result = {**manifest, "item_ids": item_ids, "summary": summarize(records)}
    if args.calibrate:
        if not seen:
            raise ValueError("calibration collected no candidates")
        result.update(threshold=float(torch.tensor(seen).quantile(args.quantile)), candidates=len(seen))
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({"output": str(output), "summary": result["summary"]}), flush=True)


if __name__ == "__main__":
    main()
