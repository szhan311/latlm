"""Reference scheduling, prefill and incremental decoding for task evaluation."""
from __future__ import annotations

import torch

from .lattice import ProductLatticeState
from .task_layout import render


def select(policy, *, coords, entropy, width, threshold):
    order = sorted(range(len(coords)), key=lambda i: coords[i])
    if policy == "raster":
        return order[:1]
    if policy == "fixed":
        return order[:width]
    if policy == "adaptive":
        # Veto within the head, commit fewer instead of reaching deeper: on a
        # chain the rows behind a vetoed cell depend on it even more, so
        # backfilling replaces one premature commit with a worse one.
        head = order[:width]
        taken = [i for i in head if entropy[i] <= threshold]
        return taken or order[:1]
    taken = [i for i in order if entropy[i] <= threshold][:width]
    return taken or order[:1]


def structural_mask(packed, specials):
    """Cells whose token is an anchor, terminator or padding rather than text."""

    ids = {specials.bos, specials.sot, specials.eol, specials.void}
    rows, cols = packed.targets.shape
    return {(r, c): int(packed.targets[r, c]) in ids
            for r in range(rows) for c in range(cols)}


@torch.no_grad()
def prefill(model, packed, context_rows, row_window=None, *, fast_state=False, cache_only=False,
            fused=False):
    """Commit the rule rows and build their cache from one batched forward.

    The cache must encode each rule cell under the same round structure
    training used (raster order); a cell-by-cell replay does that in 576
    sequential passes, this harvests the identical keys and values from a
    single batched pass (verified equal to 7e-9).
    """

    rows, cols = packed.targets.shape
    state = ProductLatticeState.empty(rows, cols)
    if fast_state and context_rows:
        state.token_ids[:context_rows].copy_(packed.targets[:context_rows])
        state.committed[:context_rows] = True
        state.commit_rounds[:context_rows] = torch.arange(context_rows * cols).reshape(context_rows, cols)
        state.legal_since[:context_rows] = -1
        if context_rows < rows:
            state.legal_since[context_rows, 0] = (context_rows - 1) * cols + 1
    else:
        for r in range(context_rows):
            for c in range(cols):
                state.commit([(r, c)], [int(packed.targets[r, c])])
    return state, cache_from_state(model, packed, state, row_window=row_window,
                                   cache_only=cache_only, fused=fused)


@torch.no_grad()
def cache_from_state(model, packed, state, *, row_window=None, cache_only=True, fused=False):
    """Harvest K/V for an arbitrary committed prefix and its exact history."""
    from .data import TrainingExample, build_compact_batch
    from .model import LatLMCache

    example = TrainingExample(state=state.clone(), targets=packed.targets,
                              content_mask=packed.content_mask)
    batch = build_compact_batch(
        [example], row_window=model.row_window if row_window is None else row_window,
        column_scale=model.column_scale, row_scale=model.row_scale,
        drop_void=model.void_token_id).to(model.device)

    if fused:
        from .fused_prefill import fused_prefix_cache
        return fused_prefix_cache(model, batch)

    harvested = []
    originals = []
    for layer in model.layers:
        original = layer.attention.project
        originals.append(original)
        def wrapped(x, coords, kv_bias=None, _orig=original):
            q, k, v = _orig(x, coords, kv_bias)
            harvested.append((k, v))
            return q, k, v
        layer.attention.project = wrapped
    try:
        model(batch, return_logits=not cache_only)
    finally:
        for layer, original in zip(model.layers, originals):
            layer.attention.project = original
    cache = LatLMCache(
        tuple(k for k, _ in harvested), tuple(v for _, v in harvested),
        int(batch.valid.sum()), batch.coords[0, :, 0].to(model.device),
    )
    return cache


@torch.no_grad()
def decode(model, prefix, packed, structural, *, policy, width, threshold,
           collect=None, scorer=None, free_rows=False, specials=None,
           temperature=0.0, top_p=0.95, generator=None, observer=None, counts=None,
           blocked=None, stagger=None):
    """Decode the content cells; row structure is taken from the reference.

    Anchors, end-of-line and padding cells are committed from the reference as
    soon as they are legal, without a forward pass and without counting a
    round. Predicting where a row ends is a real problem, but a separate one:
    left to the model here it fills every column and no scheduling difference
    could be read off the result -- for templated reasoning rows. With
    ``free_rows`` (needs ``specials``) only the row anchors are given: a row
    ends when the model emits <eol> (or hits the last column), and the
    decoder pads it with <void>, as in free-running generation. For tasks
    where the model determines the line length.

    Two structural controls share the fixed schedule's row-major order:
    ``oracle`` skips any cell that ``blocked(coord, ended)`` says still waits
    for a row that has not ended (a task-aware oracle that knows the
    dependency edges but not the values), and ``stagger`` (``(s, first_row)``)
    lets a row commit column c only once the row above has committed column
    c + s or has ended -- a fixed line-start delay with no model signal.
    """

    prefix_state, prefix_cache = prefix
    state = prefix_state.clone()
    cache = prefix_cache
    rounds = 0
    ended = [False] * state.rows
    while True:
        # Give away the structural cells first, so the frontier the policy
        # sees contains only decisions the model actually makes.
        while True:
            if free_rows:
                given = [c for c in state.frontier() if (c[1] == 0) or ended[c[0]]]
                values = [int(packed.targets[r, c]) if c == 0 else specials.void for r, c in given]
            else:
                given = [c for c in state.frontier() if structural[c]]
                values = [int(packed.targets[r, c]) for r, c in given]
            if not given:
                break
            state.commit(given, values)
            cache = model.append_committed(cache, state, given, values)
        frontier = state.frontier()
        if not frontier:
            break
        scores = model.score_frontier(state, cache=cache)
        logits = scores.logits.float()
        if free_rows:
            logits[:, [specials.bos, specials.sot, specials.void]] = float("-inf")
        probabilities = logits.softmax(-1)
        entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(-1)
        # The veto signal defaults to entropy; a scorer replaces it with a
        # learned wait value read off the same forward's hidden states.
        signal = (entropy if scorer is None
                  else scorer(logits, len(scores.coords), list(scores.coords)))
        if collect is not None:
            collect.extend(signal.tolist())
        if policy == "counts":
            # Diagnostic control: commit as many cells per round as a reference
            # gate run did on this problem (`counts`, one entry per round), but
            # always the first ones in row-major order. Separates "how many"
            # from "which" in the gate's schedule.
            if counts is None:
                raise ValueError("counts policy: no reference schedule for this problem")
            order = sorted(range(len(scores.coords)), key=lambda i: scores.coords[i])
            k = counts[rounds] if rounds < len(counts) else 1
            chosen = order[:max(1, min(k, width))]
        elif policy == "oracle":
            order = sorted(range(len(scores.coords)), key=lambda i: scores.coords[i])
            free = [i for i in order if not blocked(scores.coords[i], ended)]
            chosen = (free or order[:1])[:width]
        elif policy == "stagger":
            s, first_row = stagger
            order = sorted(range(len(scores.coords)), key=lambda i: scores.coords[i])

            def released(rc):
                r, c = rc
                return (r <= first_row or ended[r - 1] or c + s >= state.cols
                        or bool(state.committed[r - 1, c + s]))
            free = [i for i in order if released(scores.coords[i])]
            chosen = (free or order[:1])[:width]
        elif policy == "fixed_tail":
            # LCLM's sequential answer tail as a lattice policy: fixed width on
            # every row but the last, which is held until no other row is open.
            # (A blocked row is behind an open row that is in the frontier, so
            # "another row in the frontier" is "another row not yet ended".)
            order = sorted(range(len(scores.coords)), key=lambda i: scores.coords[i])
            others = [i for i in order if scores.coords[i][0] != state.rows - 1]
            chosen = (others or order)[:width]
        else:
            chosen = select(policy, coords=list(scores.coords), entropy=signal,
                            width=width, threshold=threshold)
        coords = [scores.coords[i] for i in chosen]
        if temperature > 0:
            from .graph_decode import _sample
            sampled = _sample(logits, temperature, top_p, generator)
            values = [int(sampled[i]) for i in chosen]
        else:
            values = [int(logits[i].argmax()) for i in chosen]
        if observer is not None:
            observer({"round": rounds + 1, "coords": [list(c) for c in scores.coords],
                      "greedy": logits.argmax(-1).tolist(), "entropy": entropy.tolist(),
                      "signal": signal.tolist(), "selected": chosen,
                      "committed_values": values})
        if free_rows:
            for (r, c), v in zip(coords, values):
                if v == specials.eol or c == state.cols - 1:
                    ended[r] = True
        state.commit(coords, values)
        cache = model.append_committed(cache, state, coords, values)
        rounds += 1
    return state, rounds


def rows_text(state, tokenizer, specials, first_row):
    """The decoded text of every row from `first_row` on (answer row last)."""
    return [answer_text(state, tokenizer, specials, row) for row in range(first_row, state.rows)]


def answer_text(state, tokenizer, specials, row):
    structural = {specials.bos, specials.sot, specials.eol, specials.void}
    ids = [int(state.token_ids[row, col]) for col in range(state.cols)
           if bool(state.committed[row, col])
           and int(state.token_ids[row, col]) not in structural]
    return tokenizer.decode(ids).strip()
