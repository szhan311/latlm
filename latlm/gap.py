"""Lattice-vs-twin bits per byte at matched conditioning (the Table 3 protocol).

Both models score the same held-out six-line windows. The lattice is scored
under the row-major trajectory -- one cell per round, so every cell sees
exactly the autoregressive prefix -- laid out as one sequence; the twin
scores the same lines as its training stream lays them out
([bos, sot, line, eol, line, eol, ...]). Bits per byte over content tokens
only, per document, then a paired document-level bootstrap of the relative
gap (lattice - twin) / twin.

Rebuilt into the package on 2026-08-24 after the scratch copy was lost to a
reboot; validated against the recorded 14M result (AR 1.2929, lattice
1.4198, gap 9.81% at seed 20260821, n=1024).

  python -m latlm.gap --lattice runs/stage1 --ar runs/ar_baseline --output runs/gap.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .ar_baseline import CausalLM
from .data import build_compact_batch, sample_packed_lattice
from .memmap_corpus import MemmapLatticeCorpus
from .model import FrontierCoupledTransformer
from .pretraining import StructuralTokens
from .stage1 import Stage1ExperimentConfig, _load_tokenizer


def _corpus_label(config):
    """Keep machine-specific paths from older checkpoints out of reports."""
    path = config.get("tokenized_corpus")
    return Path(path).name if path and Path(path).is_absolute() else path


def load_lattice(directory, device, specials=None):
    """(model, step, what it was trained on) -- the last so a cross-rendering
    score records both the training and the evaluation unit."""
    ck = torch.load(Path(directory) / "checkpoint.pt", map_location=device, weights_only=False)
    model = FrontierCoupledTransformer.from_checkpoint(ck, specials, device)
    experiment = ck.get("experiment_config", {})
    return model, ck.get("step"), {"corpus": _corpus_label(experiment), "reflow": experiment.get("reflow")}


def load_ar(directory, vocab_size, device):
    ck = torch.load(Path(directory) / "checkpoint.pt", map_location=device, weights_only=False)
    return CausalLM.from_checkpoint(ck, vocab_size, device), ck.get("step"), {"corpus": _corpus_label(ck["config"])}


def documents_from_shard(path, tokenizer, specials, *, rows, n_docs, seed, max_line_tokens=64):
    """Lattices from a raw ClimbMix parquet shard, rows built as corpus_build
    builds them (sentence split, 64-token wrap); the first `rows` rows of each
    document with at least that many. For scoring text outside the memmap corpus."""
    import pyarrow.parquet as pq
    from .corpus_build import _split_sentences
    from .lattice import pack_token_lines
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(seed)).tolist()
    packed = []
    for i in order:
        lines = [s for line in texts[i].splitlines() if line.strip() for s in _split_sentences(line)]
        units = []
        for ids in tokenizer(lines, add_special_tokens=False)["input_ids"]:
            units += [ids[j:j + max_line_tokens] for j in range(0, len(ids), max_line_tokens)]
        if len(units) < rows:
            continue
        packed.append(pack_token_lines(units[:rows], bos_token_id=specials.bos, sot_token_id=specials.sot,
                                       eol_token_id=specials.eol, void_token_id=specials.void))
        if len(packed) == n_docs:
            break
    return packed


def raster_example(packed, generator, schedule: str = "row"):
    """The whole grid committed along one trajectory: "row" scores every
    cell under sequential conditioning; "diagonal" under the fixed waterfall
    (every frontier cell each round, rows one cell apart), the visibility of
    a line-parallel decoder."""
    total = packed.targets.numel()
    example = sample_packed_lattice(packed, num_committed=total - 1, schedule=schedule,
                                    generator=generator)
    while True:
        frontier = example.state.frontier()
        if not frontier:
            break
        example.state.commit(frontier, [int(packed.targets[r, c]) for r, c in frontier])
    return example


@torch.no_grad()
def score_lattice(model, examples, tokenizer, device, batch_size=16):
    byte_cache = {}
    nll = np.zeros(len(examples)); nbytes = np.zeros(len(examples))
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        batch = build_compact_batch(chunk, column_scale=model.column_scale, drop_void=model.void_token_id,
                                    row_scale=model.row_scale, row_window=model.row_window).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(batch)
        losses = F.cross_entropy(logits.float().transpose(1, 2), batch.targets,
                                 ignore_index=-100, reduction="none")
        content = batch.is_query & batch.valid & batch.content_targets
        for i in range(len(chunk)):
            m = content[i]
            nll[start + i] = float(losses[i][m].sum())
            toks = batch.targets[i][m].tolist()
            nbytes[start + i] = sum(_token_bytes(tokenizer, t, byte_cache) for t in toks)
    return nll, nbytes


def ar_sequence(packed, specials):
    tokens = [specials.bos, specials.sot]; flags = [False, False]
    for line in packed.unpack_lines():
        tokens += line; flags += [True] * len(line)
        tokens.append(specials.eol); flags.append(False)
    return tokens, flags


def lclm_layout(packed, specials, config):
    """The packed document's lines compiled into the Line-Coupled Language
    Model's row (warmup, waterfall, tail), so the model is scored under the
    conditioning it was trained for; content targets only."""
    from .lclm_layout import compile_doc
    lines = [list(line) for line in packed.unpack_lines() if len(line)]
    lay = compile_doc(lines, bos=specials.bos, sot=specials.sot, sot_tail=specials.void, eot=specials.eol,
                      stride=config["rope_stride"], warmup_threshold=config["warmup_threshold"])
    special = {specials.bos, specials.sot, specials.eol, specials.void}
    keep = [t >= 0 and t not in special for t in lay.targets]
    return lay.tokens, lay.targets, lay.rope_idx, keep


@torch.no_grad()
def score_lclm(model, layouts, tokenizer, device, batch_size=16):
    byte_cache = {}
    nll = np.zeros(len(layouts)); nbytes = np.zeros(len(layouts))
    for start in range(0, len(layouts), batch_size):
        chunk = layouts[start:start + batch_size]
        width = max(len(t) for t, _, _, _ in chunk)
        tokens = torch.zeros(len(chunk), width, dtype=torch.long)
        targets = torch.zeros(len(chunk), width, dtype=torch.long)
        rope = torch.zeros(len(chunk), width, dtype=torch.long)
        keep = torch.zeros(len(chunk), width, dtype=torch.bool)
        for i, (t, y, r, k) in enumerate(chunk):
            n = len(t)
            tokens[i, :n] = torch.tensor(t); targets[i, :n] = torch.tensor(y).clamp_min(0)
            rope[i, :n] = torch.tensor(r); keep[i, :n] = torch.tensor(k)
        logits = model(tokens.to(device), rope.to(device))
        losses = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), targets.to(device), reduction="none").cpu()
        for i, (t, y, r, k) in enumerate(chunk):
            nll[start + i] = float((losses[i] * keep[i]).sum())
            toks = [yy for yy, kk in zip(y, k) if kk]
            nbytes[start + i] = sum(_token_bytes(tokenizer, tt, byte_cache) for tt in toks)
    return nll, nbytes


@torch.no_grad()
def score_ar(model, sequences, tokenizer, device, batch_size=16):
    byte_cache = {}
    nll = np.zeros(len(sequences)); nbytes = np.zeros(len(sequences))
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start:start + batch_size]
        width = max(len(t) for t, _ in chunk)
        padded = torch.zeros((len(chunk), width), dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.bool)
        for i, (t, f) in enumerate(chunk):
            padded[i, :len(t)] = torch.tensor(t); mask[i, :len(f)] = torch.tensor(f)
        padded = padded.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(padded[:, :-1])
        losses = F.cross_entropy(logits.float().transpose(1, 2), padded[:, 1:], reduction="none")
        tmask = mask[:, 1:].to(device)
        for i in range(len(chunk)):
            nll[start + i] = float((losses[i] * tmask[i]).sum())
            toks = padded[i, 1:][tmask[i]].tolist()
            nbytes[start + i] = sum(_token_bytes(tokenizer, t, byte_cache) for t in toks)
    return nll, nbytes


def _token_bytes(tokenizer, token, cache):
    if token not in cache:
        cache[token] = len(tokenizer.decode([token]).encode("utf-8"))
    return cache[token]


def bootstrap(ar_nll, ar_bytes, lat_nll, lat_bytes, seed, resamples=4000):
    n = len(ar_nll)
    def bpb(nll, b, idx): return nll[idx].sum() / (b[idx].sum() * math.log(2))
    rng = np.random.default_rng(seed)
    ar, lat, gap = np.empty(resamples), np.empty(resamples), np.empty(resamples)
    for k in range(resamples):
        idx = rng.integers(0, n, n)
        a, l = bpb(ar_nll, ar_bytes, idx), bpb(lat_nll, lat_bytes, idx)
        ar[k], lat[k], gap[k] = a, l, 100 * (l - a) / a
    all_idx = np.arange(n)
    a0, l0 = bpb(ar_nll, ar_bytes, all_idx), bpb(lat_nll, lat_bytes, all_idx)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"ar_bpb": float(a0), "ar_ci95": ci(ar), "lattice_bpb": float(l0), "lattice_ci95": ci(lat),
            "gap_pct": float(100 * (l0 - a0) / a0), "gap_ci95_pct": ci(gap)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lattice", required=True)
    p.add_argument("--ar", default=None, help="AR twin directory; omit to score the lattice alone")
    p.add_argument("--lclm", default=None, help="Line-Coupled Language Model directory (ar_baseline --layout lclm), scored under its own layout")
    p.add_argument("--corpus", default="data/tokenized")
    p.add_argument("--reflow", action="store_true")
    p.add_argument("--lattice-schedule", choices=("row", "diagonal"), default="row",
                   help="conditioning under which the lattice is scored: sequential (row) or the fixed waterfall (diagonal)")
    p.add_argument("--fixed-block", type=int, default=None)
    p.add_argument("--n-docs", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20260821)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    device = torch.device(args.device)
    tokenizer = _load_tokenizer(Stage1ExperimentConfig(tokenizer_name="tokenizers/base", local_files_only=True))
    specials = StructuralTokens.from_tokenizer(tokenizer)
    corpus = MemmapLatticeCorpus(args.corpus, rows=6, specials=specials, document_range=(0.98, 1.0),
                                 reflow=args.reflow, fixed_block=args.fixed_block)
    gen = torch.Generator().manual_seed(args.seed)
    packed_docs = [corpus.sample_packed(gen) for _ in range(args.n_docs)]
    lattice, lstep, lattice_trained_on = load_lattice(args.lattice, device, specials)
    traj_gen = torch.Generator().manual_seed(args.seed + 1)
    examples = [raster_example(pk, traj_gen, args.lattice_schedule) for pk in packed_docs]
    lat_nll, lat_bytes = score_lattice(lattice, examples, tokenizer, device)
    result = {"lattice": args.lattice, "ar": args.ar, "corpus": args.corpus, "reflow": args.reflow,
              "lattice_schedule": args.lattice_schedule,
              "lattice_trained_on": lattice_trained_on, "lattice_step": lstep,
              "n_docs": args.n_docs, "seed": args.seed}
    if args.ar:
        ar, astep, ar_trained_on = load_ar(args.ar, len(tokenizer), device)
        ar_nll, ar_bytes = score_ar(ar, [ar_sequence(pk, specials) for pk in packed_docs], tokenizer, device)
        result.update(ar_trained_on=ar_trained_on, ar_step=astep,
                      **bootstrap(ar_nll, ar_bytes, lat_nll, lat_bytes, args.seed))
    else:  # lattice alone: same documents, so the number is comparable to a recorded twin score
        result.update(bootstrap(lat_nll, lat_bytes, lat_nll, lat_bytes, args.seed))
        for k in ("ar_bpb", "ar_ci95", "gap_pct", "gap_ci95_pct"):
            result.pop(k)
    if args.lclm:  # the Line-Coupled Language Model under its own layout, against the twin
        ck = torch.load(Path(args.lclm) / "checkpoint.pt", map_location="cpu", weights_only=False, mmap=True)
        lclm_cfg = ck["config"]; del ck
        lclm, cstep, lclm_trained_on = load_ar(args.lclm, len(tokenizer), device)
        lclm_nll, lclm_bytes = score_lclm(lclm, [lclm_layout(pk, specials, lclm_cfg) for pk in packed_docs], tokenizer, device)
        own = bootstrap(lat_nll, lat_bytes, lclm_nll, lclm_bytes, args.seed)
        result.update(lclm_trained_on=lclm_trained_on, lclm_step=cstep, lclm_bpb=own["lattice_bpb"], lclm_ci95=own["lattice_ci95"])
        if args.ar:
            vs = bootstrap(ar_nll, ar_bytes, lclm_nll, lclm_bytes, args.seed)
            result.update(lclm_gap_pct=vs["gap_pct"], lclm_gap_ci95_pct=vs["gap_ci95_pct"])
    json.dump(result, open(args.output, "w"), indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
