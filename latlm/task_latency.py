"""Joint task accuracy and request latency, with frozen validation calibration.

Uses an existing result JSON for the task/checkpoint specification. Output is
new, immutable, and accompanied by per-problem predictions and raw timings.
Allocation/capture/warm-up are excluded and reported; prompt prefill, cache
loading, anchors, rescoring, scheduling, token selection, and text decoding
are timed. Tokenization, correctness scoring, and disk I/O are excluded.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import numpy as np
import torch

from .ar_finetune import decode_rows, flatten, generate
from .pretraining import StructuralTokens
from .task_decode import decode, prefill, rows_text, structural_mask
from .reasoning_trace_eval import examples, file_id, render_example, summarize, synchronize
from .stage1 import Stage1ExperimentConfig, _load_tokenizer
from .task_graph_decode import TaskARDecoder, TaskLatticeDecoder
from .trace_scoring import score_rows


def json_write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def latency_summary(records):
    summary = summarize(records)
    rng = np.random.default_rng(20261108)
    for policy, result in summary.items():
        rows = [r for r in records if r["policy"] == policy]
        values = np.array([r["seconds"] * 1000 for r in rows])
        accuracy = sum(r["metrics"]["full_trace_correct"] for r in rows) / len(rows)
        indices = rng.integers(0, len(rows), size=(2000, len(rows)))
        # Wilson intervals remain informative at 0/n and n/n successes.
        z, n = 1.959963984540054, len(rows)
        denominator = 1 + z * z / n
        center = (accuracy + z * z / (2 * n)) / denominator
        radius = z * math.sqrt(accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) / denominator
        result.update(mean_latency_ms=float(values.mean()),
                      median_latency_ms=float(np.median(values)),
                      p95_latency_ms=float(np.quantile(values, .95)),
                      mean_latency_ms_ci95=np.quantile(values[indices].mean(1), [.025, .975]).tolist(),
                      accuracy_wilson_ci95=[max(0, center - radius), min(1, center + radius)])
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="original result JSON specifying checkpoint and task")
    p.add_argument("--output", required=True)
    p.add_argument("--backend", choices=("reference", "static", "graph"), default="graph")
    p.add_argument("--attention", choices=("sdpa", "flash"), default="sdpa")
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--examples", type=int)
    p.add_argument("--example-offset", type=int)
    p.add_argument("--split", choices=("validation", "test"))
    p.add_argument("--policies", nargs="+", choices=("raster", "fixed", "defer"), default=["raster", "fixed", "defer"])
    p.add_argument("--quantiles", type=float, nargs="+", default=[.95])
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--calibration")
    p.add_argument("--selected-only", action="store_true", help="evaluate the validation-selected quantile, or AR-ORDER if calibration failed")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--verify-reference", type=int, default=0)
    args = p.parse_args()
    if args.repeats < 1 or any(not 0 <= q <= 1 for q in args.quantiles):
        p.error("positive repeats and quantiles in [0,1] required")
    if args.calibrate and args.calibration:
        p.error("choose calibration collection or a frozen calibration file")
    if args.attention == "flash" and (args.dtype != "bfloat16" or args.backend == "reference"):
        p.error("FlashAttention task evaluation requires BF16 and a static/graph backend")
    if args.selected_only and not args.calibration:
        p.error("--selected-only needs a completed calibration file")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the joint latency experiment")
    output = Path(args.output)
    record_path = output.with_suffix(".records.jsonl")
    if output.exists() or record_path.exists() or output.with_suffix(".manifest.json").exists():
        raise FileExistsError(f"refusing to overwrite any part of {output}")
    source = json.loads(Path(args.source).read_text())
    task = SimpleNamespace(**source["args"])
    if task.model not in ("ar", "latlm") or task.temperature != 0 or task.reference_rows:
        p.error("this benchmark supports greedy AR/LatLM with generated EOL")
    if args.calibrate and task.model != "latlm":
        p.error("only LatLM needs entropy calibration")
    for key in ("examples", "example_offset", "split"):
        value = getattr(args, key)
        if value is not None:
            setattr(task, key, value)
    if args.calibrate and task.split != "validation":
        p.error("calibration must use the validation split")
    if task.examples < 1 or task.example_offset < 0:
        p.error("invalid example count/offset")
    if task.model == "latlm" and "defer" in args.policies and not (args.calibrate or args.calibration):
        p.error("DEFER requires frozen validation calibration")
    tokenizer = _load_tokenizer(Stage1ExperimentConfig(tokenizer_name=task.tokenizer_name, local_files_only=True))
    specials = StructuralTokens.from_tokenizer(tokenizer)
    checkpoint = torch.load(task.checkpoint, map_location="cpu", weights_only=False)
    settings = checkpoint.get("experiment_config", {}) if task.model == "latlm" else checkpoint.get("task", {})
    cols, context_rows = task.cols or settings.get("cols", 64), task.context_rows or settings.get("context_rows", 9)
    if task.model == "latlm":
        from .model import FrontierCoupledTransformer
        model = FrontierCoupledTransformer.from_checkpoint(checkpoint, specials, "cuda", row_window=settings.get("row_window", 6))
    else:
        from .ar_baseline import CausalLM
        model = CausalLM.from_checkpoint(checkpoint, len(tokenizer), "cuda")
    del checkpoint
    model.to(getattr(torch, args.dtype)).eval()
    device = next(model.parameters()).device
    lattice_runner, ar_runner = TaskLatticeDecoder, TaskARDecoder
    if args.attention == "flash":
        from .task_flash_decode import TaskFlashLatticeDecoder, TaskFlashARDecoder
        lattice_runner, ar_runner = TaskFlashLatticeDecoder, TaskFlashARDecoder
    runner = (lattice_runner if task.model == "latlm" else ar_runner)(model, specials, graph=args.backend == "graph")
    excluded = {"model", "checkpoint", "output", "tokenizer_name", "device", "examples", "example_offset", "split",
                "policies", "threshold", "threshold_file", "calibrate", "quantile", "save_schedule", "cols", "context_rows"}
    source_hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob("*.py")}
    protocol = {"version": "joint_task_v1", "checkpoint": file_id(task.checkpoint),
                "tokenizer": file_id(Path(task.tokenizer_name) / "tokenizer.json"),
                "model": task.model, "backend": args.backend, "dtype": args.dtype, "attention": args.attention,
                "cols": cols, "context_rows": context_rows,
                "task_parameters": {k: v for k, v in vars(task).items() if k not in excluded},
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "coordinate_protocol": {k: getattr(model, k, None) for k in ("column_scale", "row_scale", "row_window")},
                "source_sha256": source_hashes}
    if args.attention == "flash":
        import flash_attn
        protocol["flash_attn_version"] = flash_attn.__version__
        protocol["attention_note"] = "FlashAttention incremental steps with exact row-window masks via two sorted K/V banks; original task prefill semantics"
    thresholds = {}
    if args.calibration:
        cal = json.loads(Path(args.calibration).read_text())
        if cal["protocol"] != protocol or not cal["args"]["calibrate"] or cal["evaluation"]["split"] != "validation":
            raise ValueError("calibration checkpoint/backend/precision/layout/source mismatch")
        thresholds = cal["thresholds"]
        if args.selected_only:
            selected = cal["selected_quantile"]
            args.policies = ["raster"] if selected is None else ["defer"]
            args.quantiles = [] if selected is None else [selected]
        if any(str(q) not in thresholds for q in args.quantiles):
            raise ValueError("requested quantile was not calibrated")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "args": vars(args), "evaluation": vars(task), "protocol": protocol,
                "source_result": args.source, "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(device), "timing_note": __doc__,
                "structure_note": "Original packed task layout, including supplied row count and reference-derived packed width; generated EOL."}
    json_write(output.with_suffix(".manifest.json"), metadata)
    items = list(examples(task))
    # Use the original generator/index identity; correctness remains outside decoding.
    def identity(index, ex):
        return getattr(ex, "item_id", f"{task.task}/{task.split}/{index + task.example_offset}/" + hashlib.sha256(ex.question.encode()).hexdigest()[:16])

    setup_seconds = 0.0
    warmed = set()
    def prepare(packed):
        nonlocal setup_seconds
        start = time.perf_counter()
        prompt = None
        max_tokens = (packed.targets.shape[0] - context_rows) * cols
        if task.model == "ar":
            tokens, _, prompt_len = flatten(packed, specials, context_rows)
            prompt = tokens[:prompt_len]
            capacity = ((len(prompt) + max_tokens + 3 + 127) // 128) * 128
            key = capacity
            if args.backend != "reference":
                runner.prepare(capacity)
        else:
            capacity = None
            key = tuple(packed.targets.shape)
            if args.backend != "reference":
                runner.prepare(packed)
        synchronize(device)
        setup_seconds += time.perf_counter() - start
        return prompt, max_tokens, capacity, key

    @torch.no_grad()
    def run(packed, prepared, policy, threshold, collect=None, reference=False):
        prompt, max_tokens, capacity, _ = prepared
        if task.model == "ar":
            n_rows = packed.targets.shape[0] - context_rows
            if reference or args.backend == "reference":
                tokens = generate(model, prompt, n_rows, specials, device, max_tokens)
            else:
                tokens = runner.decode(prompt, n_rows, max_tokens, capacity=capacity)
            return decode_rows(tokens, tokenizer, specials), {"rounds": len(tokens)}
        if reference or args.backend == "reference":
            prefix = prefill(model, packed, context_rows)
            state, rounds = decode(model, prefix, packed, structural_mask(packed, specials),
                policy=policy, width=task.width, threshold=threshold, free_rows=True, specials=specials, collect=collect)
            stats = {"rounds": rounds}
        else:
            state, stats = runner.decode(packed, context_rows, policy=policy, width=task.width, threshold=threshold, collect=collect)
        return rows_text(state, tokenizer, specials, context_rows), stats

    entropies = []
    if args.calibrate:
        for index, ex in enumerate(items):
            packed = render_example(ex, tokenizer, specials, cols, context_rows, task.prompt_wrap)
            run(packed, prepare(packed), "fixed", float("inf"), collect=entropies)
        thresholds = {str(q): float(torch.tensor(entropies).quantile(q)) for q in args.quantiles}
        print(json.dumps({"thresholds": thresholds, "candidates": len(entropies)}), flush=True)
    policies = [("native", "raster", float("inf"))] if task.model == "ar" else [
        (f"defer_q{q}", policy, thresholds[str(q)]) if policy == "defer" else (policy, policy, float("inf"))
        for policy in args.policies for q in (args.quantiles if policy == "defer" else [None])]
    records = []
    with record_path.open("w") as stream:
        for index, ex in enumerate(items):
            packed = render_example(ex, tokenizer, specials, cols, context_rows, task.prompt_wrap)
            prepared = prepare(packed)
            # Rotate policy order to avoid always timing a given policy first.
            ordered = policies[index % len(policies):] + policies[:index % len(policies)]
            for label, policy, threshold in ordered:
                warm_key = (prepared[-1], label)
                if warm_key not in warmed:
                    run(packed, prepared, policy, threshold)
                    warmed.add(warm_key)
                times, first = [], None
                for _ in range(args.repeats):
                    synchronize(device)
                    start = time.perf_counter()
                    rows, stats = run(packed, prepared, policy, threshold)
                    synchronize(device)
                    times.append(time.perf_counter() - start)
                    signature = (rows, stats["rounds"])
                    if first is not None and signature != first:
                        raise RuntimeError("greedy output changed across timing repeats")
                    first = signature
                agreement = None
                if index < args.verify_reference and args.backend != "reference":
                    ref_rows, ref_stats = run(packed, prepared, policy, threshold, reference=True)
                    agreement = {"rows": rows == ref_rows, "rounds": stats["rounds"] == ref_stats["rounds"],
                                 "reference_rounds": ref_stats["rounds"], "reference_rows": ref_rows}
                record = {"item_id": identity(index, ex), "policy": label,
                    "mode": getattr(ex, "mode", getattr(task, "kind", task.task)),
                    "depth": getattr(ex, "depth", len(ex.steps)), "question": ex.question,
                    "reference_rows": [*ex.steps, ex.answer], "rows": rows, **stats,
                    "seconds": statistics.median(times), "latency_seconds": times,
                    "metrics": score_rows(ex, rows, task.task), "packed_shape": list(packed.targets.shape),
                    "reference_agreement": agreement}
                records.append(record)
                stream.write(json.dumps(record) + "\n")
                stream.flush()
            print(json.dumps({"completed": index + 1, "total": len(items)}), flush=True)
    result = {**metadata, "thresholds": thresholds, "entropy_candidates": len(entropies),
              "setup_seconds": setup_seconds, "summary": latency_summary(records)}
    if args.calibrate:
        acceptable = [q for q in args.quantiles if result["summary"].get(f"defer_q{q}", {}).get("full_trace_correct") == 1.0]
        result["selected_quantile"] = max(acceptable) if acceptable else None
        result["selection_rule"] = "Loosest candidate with zero validation full-trace error; otherwise AR-ORDER, without a correctness guarantee."
    json_write(output, result)
    print(json.dumps({"output": str(output), "summary": {k: {f: v[f] for f in ("problems", "full_trace_correct", "mean_rounds", "mean_latency_ms")} for k, v in result["summary"].items()}}), flush=True)


if __name__ == "__main__":
    main()
