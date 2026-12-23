"""Wall-clock of the lattice decode paths against the AR twin, equally
engineered: fused one-pass static (graph_decode) eager and under a CUDA
graph; the twin with its dict cache (the audit's path), static eager and
static + graph. Both models in bf16 weights (autocast would re-cast every
weight matrix on every replay).

  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python3 scripts/bench_graph_decode.py \
      --output runs/bench_graph_decode.json
"""

import argparse
import json
import statistics
import time

import torch

from latlm.gap import load_ar, load_lattice
from latlm.graph_decode import ar_free_run_static, decode_free_fused
from latlm.pretraining import StructuralTokens
from latlm.stage1 import Stage1ExperimentConfig, _load_tokenizer

p = argparse.ArgumentParser()
p.add_argument("--lattice", default="runs/stage1")
p.add_argument("--ar", default=None, help="AR twin; omit to time the lattice alone")
p.add_argument("--rows", type=int, default=6)
p.add_argument("--active-rows", type=int, default=None, help="rolling rows: at most this many rows in progress")
p.add_argument("--output", default="runs/bench_graph_decode.json")
p.add_argument("--repeats", type=int, default=3)
args = p.parse_args()

tokenizer = _load_tokenizer(Stage1ExperimentConfig(tokenizer_name="tokenizers/base", local_files_only=True))
specials = StructuralTokens.from_tokenizer(tokenizer)
model, step, _ = load_lattice(args.lattice, "cuda", specials)
model = model.to(torch.bfloat16)
ar = load_ar(args.ar, len(tokenizer), "cuda")[0].to(torch.bfloat16) if args.ar else None
seed = tokenizer.encode("The city council met on Tuesday to discuss the new budget.", add_special_tokens=False)[:12]
ROWS, COLS, ACTIVE = args.rows, 64, args.active_rows
out = {"lattice": args.lattice, "lattice_step": step, "ar": args.ar, "rows": ROWS, "cols": COLS, "active_rows": ACTIVE}
print(json.dumps(out), flush=True)


def timed(fn):
    """fn(handle) -> (result, handle). The first call builds buffers and
    captures the graph (reported as setup); the repeats reuse them."""
    torch.cuda.synchronize(); t = time.perf_counter()
    last, handle = fn(None)
    torch.cuda.synchronize(); setup = time.perf_counter() - t
    times = []
    for _ in range(args.repeats):
        torch.cuda.synchronize(); t = time.perf_counter()
        last, handle = fn(handle)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    return statistics.median(times), last, setup


# 1. exactness: fused (fp32, no graph) against score_frontier, and bf16 graph
#    against bf16 no-graph on the same greedy trajectory
from latlm.graph_decode import StaticLatticeDecoder  # noqa: E402

worst = [0.0]
model32, _, _ = load_lattice(args.lattice, "cuda", specials)
def compare(state, frontier, fast):
    ref = model32.score_frontier(state, cache=model32.build_cache(state), coords=frontier).logits.float()
    worst[0] = max(worst[0], float((ref - fast).abs().max()))
decode_free_fused(model32, specials, rows=ROWS, cols=COLS, width=6, seed_tokens=seed, on_round=compare, active_rows=ACTIVE)
out["fused_fp32_vs_reference_max_abs_logit_diff"] = worst[0]
del model32
a, _ = decode_free_fused(model, specials, rows=ROWS, cols=COLS, width=6, seed_tokens=seed, dtype=torch.bfloat16, active_rows=ACTIVE)
b, _ = decode_free_fused(model, specials, rows=ROWS, cols=COLS, width=6, seed_tokens=seed, dtype=torch.bfloat16, graph=True, active_rows=ACTIVE)
out["bf16_graph_same_greedy_tokens_as_bf16_eager"] = bool(torch.equal(a.token_ids, b.token_ids))
print(json.dumps({k: out[k] for k in list(out)[-2:]}), flush=True)

# 2. lattice timing, bf16
out["lattice"] = {}
configs = [("raster", 1, 0.0, float("inf")), ("lclm", 3, 0.0, float("inf")), ("lclm", 6, 0.0, float("inf")),
           ("lclm", 6, 1.0, float("inf")), ("defer", 6, 1.0, 2.5)]
for policy, width, temp, thr in configs:
    for path in ("fused", "fused_graph"):
        def run(handle, path=path, policy=policy, width=width, temp=temp, thr=thr):
            gen = torch.Generator(device="cuda").manual_seed(0)
            kw = dict(rows=ROWS, cols=COLS, width=width, policy=policy, threshold=thr, seed_tokens=seed,
                      temperature=temp, top_p=0.95, generator=gen, active_rows=ACTIVE)
            state, stats = decode_free_fused(model, specials, dtype=torch.bfloat16, graph=(path == "fused_graph"),
                                             decoder=handle, **kw)
            return (state, stats), stats.pop("decoder")
        sec, (state, stats), setup = timed(run)
        row = {**stats, "setup_ms": round(1000 * setup), "ms_per_round": round(1000 * sec / max(stats["rounds"], 1), 2),
               "ms_per_token": round(1000 * sec / max(stats["cells"], 1), 2)}
        out["lattice"][f"{policy}_w{width}_t{temp}_{path}"] = row
        print(json.dumps({"lattice": f"{policy} w{width} t{temp} {path}", **row}), flush=True)

# 3. AR twin timing, bf16: the audit's dict-cache step loop vs static cache + graph
def ar_dict(handle):
    gen = torch.Generator(device="cuda").manual_seed(0)
    prompt = torch.tensor([[specials.bos, specials.sot, *seed]], device="cuda")
    if True:
        cache = ar.empty_cache()
        logits = ar.step(prompt, cache, offset=0)[:, -1].float()
        offset, n, eols = prompt.shape[1], 0, 0
        from latlm.graph_decode import _sample
        for _ in range(ROWS * COLS):
            tok = int(_sample(logits, 1.0, 0.95, gen)); n += 1
            if tok == specials.eol:
                eols += 1
                if eols >= ROWS:
                    break
            logits = ar.step(torch.tensor([[tok]], device="cuda"), cache, offset=offset)[:, -1].float(); offset += 1
    return n, None
def ar_static(handle, graph):
    gen = torch.Generator(device="cuda").manual_seed(0)
    tokens, dec = ar_free_run_static(ar, specials, seed, rows=ROWS, max_tokens=ROWS * COLS, generator=gen,
                                     dtype=torch.bfloat16, graph=graph, decoder=handle)
    return len(tokens), dec
out["ar"] = {}
ar_paths = () if ar is None else (("dict_cache", ar_dict), ("static", lambda h: ar_static(h, False)), ("static_graph", lambda h: ar_static(h, True)))
for name, fn in ar_paths:
    sec, n, setup = timed(fn)
    out["ar"][name] = {"tokens": n, "setup_ms": round(1000 * setup), "ms_per_token": round(1000 * sec / max(n, 1), 2)}
    print(json.dumps({"ar": name, **out["ar"][name]}), flush=True)

json.dump(out, open(args.output, "w"), indent=2)
print(json.dumps({"output": args.output}))
