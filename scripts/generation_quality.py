"""Generation quality of a lattice checkpoint, free-running on the fast
decoder: the AR twin's bits per byte on the generated rows (fluency judge),
distinct-3 (repetition), row termination and row length against the corpus,
per policy -- the §52 audit's quality panel, on `graph_decode`.

  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python3 scripts/generation_quality.py \\
      --lattice runs/stage1 --output runs/quality_epoch.json
"""

import argparse
import json
import math
import statistics

import torch

from latlm.gap import documents_from_shard, load_ar, load_lattice, score_ar
from latlm.graph_decode import decode_free_fused
from latlm.memmap_corpus import MemmapLatticeCorpus
from latlm.pretraining import StructuralTokens
from latlm.stage1 import Stage1ExperimentConfig, _load_tokenizer

p = argparse.ArgumentParser()
p.add_argument("--lattice", default="runs/stage1")
p.add_argument("--ar", default=None, help="AR twin as fluency judge; omit to skip the judge")
p.add_argument("--corpus", default="data/tokenized")
p.add_argument("--shard", default=None, help="raw ClimbMix parquet shard as the prompt source instead of the memmap corpus")
p.add_argument("--prompts", type=int, default=48)
p.add_argument("--seed-tokens", type=int, default=12)
p.add_argument("--rows", type=int, default=6)
p.add_argument("--cols", type=int, default=64)
p.add_argument("--active-rows", type=int, default=None, help="rolling rows: at most this many rows in progress")
p.add_argument("--output", required=True)
args = p.parse_args()

device = torch.device("cuda")
tok = _load_tokenizer(Stage1ExperimentConfig(tokenizer_name="tokenizers/base", local_files_only=True))
sp = StructuralTokens.from_tokenizer(tok)
lattice, step, _ = load_lattice(args.lattice, device, sp)
lattice = lattice.to(torch.bfloat16)
ar = load_ar(args.ar, len(tok), device)[0] if args.ar else None
if args.shard:
    docs = documents_from_shard(args.shard, tok, sp, rows=args.rows, n_docs=args.prompts, seed=11)
else:
    corpus = MemmapLatticeCorpus(args.corpus, rows=args.rows, specials=sp, document_range=(0.98, 1.0))
    gen = torch.Generator().manual_seed(11)
    docs = [corpus.sample_packed(gen) for _ in range(args.prompts)]
seeds = [[int(x) for x in pk.targets[0][1:args.seed_tokens + 1]] for pk in docs]
real_rows = [[[int(t) for t in line] for line in pk.unpack_lines()] for pk in docs]
structural = {sp.bos, sp.sot, sp.eol, sp.void}


def rows_of(state):
    rows, ended = [], []
    for r in range(state.rows):
        toks = [int(state.token_ids[r, c]) for c in range(state.cols) if bool(state.committed[r, c])]
        ended.append(sp.eol in toks)
        rows.append([t for t in toks if t not in structural])
    return rows, ended


def sequences(row_lists):
    out = []
    for rows in row_lists:
        tokens, flags = [sp.bos, sp.sot], [False, False]
        for line in rows:
            tokens += line; flags += [True] * len(line)
            tokens.append(sp.eol); flags.append(False)
        out.append((tokens, flags))
    return out


def judge(row_lists):
    if ar is None:
        return None
    nll, nbytes = score_ar(ar, sequences(row_lists), tok, device)
    return float(nll.sum() / (nbytes.sum() * math.log(2)))


def distinct3(row_lists):
    grams, total = set(), 0
    for rows in row_lists:
        for line in rows:
            for i in range(len(line) - 2):
                grams.add(tuple(line[i:i + 3])); total += 1
    return len(grams) / max(total, 1)


out = {"lattice": args.lattice, "step": step, "prompts": args.prompts, "rows": args.rows, "active_rows": args.active_rows, "shard": args.shard,
       "real_continuation_twin_bpb": judge(real_rows),
       "corpus_mean_row_tokens": statistics.mean(len(l) for rows in real_rows for l in rows),
       "real_distinct3": distinct3(real_rows), "policies": {}}
print(json.dumps({k: v for k, v in out.items() if k != "policies"}), flush=True)

# deferral threshold: 60th percentile of entropies seen in width-6 warm-ups on 4 prompts
warm = []
cache = {}
for s in seeds[:4]:
    trace = []
    _, st = decode_free_fused(lattice, sp, rows=args.rows, cols=args.cols, width=6, policy="lclm", seed_tokens=s,
                              temperature=1.0, generator=torch.Generator(device=device).manual_seed(0),
                              dtype=torch.bfloat16, graph=True, decoder=cache.get("d"), trace=trace, tokenizer=tok,
                              active_rows=args.active_rows)
    cache["d"] = st["decoder"]
    warm += [c["entropy"] for t in trace for c in t["candidates"]]
warm.sort()
threshold = warm[int(0.6 * (len(warm) - 1))]
out["defer_threshold"] = threshold
samples = {}
for key, policy, width, temp in (("raster", "raster", 1, 1.0), ("w3", "lclm", 3, 1.0), ("w6", "lclm", 6, 1.0),
                                  ("w6_greedy", "lclm", 6, 0.0), ("defer6", "defer", 6, 1.0)):
    rows_all, ended_all, rounds_all, content = [], [], 0, 0
    for i, s in enumerate(seeds):
        state, st = decode_free_fused(lattice, sp, rows=args.rows, cols=args.cols, width=width, policy=policy,
                                      threshold=threshold, seed_tokens=s, temperature=temp, top_p=0.95,
                                      generator=torch.Generator(device=device).manual_seed(100 + i),
                                      dtype=torch.bfloat16, graph=True, decoder=cache.get("d"), active_rows=args.active_rows)
        cache["d"] = st["decoder"]
        rows, ended = rows_of(state)
        rows[0] = rows[0][len(s):]
        rows_all.append(rows); ended_all.append(ended); rounds_all += st["rounds"]
        content += sum(len(r) for r in rows)
        if i < 2:
            samples.setdefault(key, []).append(tok.decode([t for r in rows for t in r + [sp.eol]]).replace("<eol>", " | ")[:400])
    out["policies"][key] = {
        "twin_bpb": judge(rows_all), "distinct3": distinct3(rows_all),
        "rows_terminated": sum(sum(e) for e in ended_all) / (args.rows * args.prompts),
        "mean_row_tokens": statistics.mean(len(r) for rows in rows_all for r in rows),
        "cells_per_round": content / max(rounds_all, 1),
    }
    print(json.dumps({key: {k: (round(v, 3) if v is not None else None) for k, v in out["policies"][key].items()}}), flush=True)
out["samples"] = samples
json.dump(out, open(args.output, "w"), indent=2)
print(json.dumps({"output": args.output}))
