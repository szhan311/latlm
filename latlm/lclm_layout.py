"""The Line-Coupled Language Model's training layout (Li et al., 2026,
arXiv:2609.07129), ported from `nanochat/data/multithread_layout.py` and
`multithread_dataloader.build_doc_v4` of github.com/duoduoyeah/lclm so that
our LCLM baseline is their method on our data, scale and optimizer.

A document is a list of lines (token rows). Its v4 layout is:

  warmup  the leading lines, taken one at a time until their content first
          exceeds `warmup_threshold` tokens (16): sequential, one token per
          step, like an ordinary causal LM;
  middle  the remaining lines except the last, run as an uncapped
          waterfall: at step w every line t <= w emits its (w - t)-th token,
          so a new line starts every step and lines stagger by one token;
  tail    the last line, held until every middle line has finished and then
          decoded sequentially, so the document's last line sees all of it.

Row order is the emission order above; attention is plain causal over the
row, so a line's token at step w sees the tokens of earlier-numbered lines
at the same step (ordered, not mutual). Positions are 1-D rotary indices
`line * stride + step` (stride 256), so relative position decomposes into a
cross-line and a within-line offset. Targets are the next token of the same
line; a non-tail line's last token targets <eot>, the tail's targets <bos>.

Special tokens map onto ours: <bos>, <sot> as they are; their target-only
<eot> is our <eol>; their <sot_tail> marker is our <void>, which the
void-free layouts never use as an input.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    tokens: list[int]
    targets: list[int]      # -1 where unsupervised
    rope_idx: list[int]
    thread: list[int]       # line index per position (for diagnostics)


def build_doc(lines: list[list[int]], warmup_threshold: int = 16) -> tuple[list, list, list | None]:
    """(warmup, middle, tail) line groups, as `build_doc_v4`."""
    assert lines and all(lines)
    if len(lines) == 1:
        return [lines[0]], [], None
    prefix, tail = lines[:-1], lines[-1]
    if warmup_threshold > 0:
        acc, warmup_end = 0, len(prefix) - 1
        for i, line in enumerate(prefix):
            acc += len(line)
            if acc > warmup_threshold:
                warmup_end = i
                break
        n_warmup = warmup_end + 1
    else:
        n_warmup = 1
    return prefix[:n_warmup], prefix[n_warmup:], tail


def compile_doc(lines: list[list[int]], *, bos: int, sot: int, sot_tail: int, eot: int,
                stride: int = 256, warmup_threshold: int = 16) -> Layout:
    """Row order, targets and rotary indices of one document (uncapped v4)."""
    warmup, middle, tail = build_doc(lines, warmup_threshold)
    return compile_groups(warmup, middle, tail, bos=bos, sot=sot, sot_tail=sot_tail, eot=eot, stride=stride)


def compile_groups(warmup: list, middle: list, tail: list | None, *, bos: int, sot: int, sot_tail: int,
                   eot: int, stride: int = 256) -> Layout:
    """`compile_doc` with the line groups given explicitly (a task's prompt
    lines as the sequential warmup, its solution rows as the waterfall, its
    answer row as the tail: their SFT rule)."""
    tokens, rope, thread, step = [], [], [], []

    def emit(tok, t, ls):
        tokens.append(tok); thread.append(t); step.append(ls); rope.append(t * stride + ls)

    emit(bos, 0, 0)
    for ls, tok in enumerate(warmup[0], start=1):
        emit(tok, 0, ls)
    t = 1
    for line in warmup[1:]:
        emit(sot, t, 0)
        for ls, tok in enumerate(line, start=1):
            emit(tok, t, ls)
        t += 1
    base, K = t, len(middle)
    tail_thread = base + K if tail is not None else None
    if K:
        lengths = [len(line) for line in middle]
        last_round = max(i + lengths[i] for i in range(K))
        if tail_thread is not None:
            last_round = max(last_round, K)  # include the anchor even after empty lines
        for w in range(last_round + 1):
            for i in range(K):
                ls = w - i
                if ls < 0 or ls > lengths[i]:
                    continue
                emit(sot if ls == 0 else middle[i][ls - 1], base + i, ls)
            if tail_thread is not None and w == K:
                emit(sot, tail_thread, 0)
    elif tail is not None:
        emit(sot, tail_thread, 0)
    if tail is not None:
        emit(sot_tail, tail_thread, 1)
        for ls, tok in enumerate(tail, start=2):
            emit(tok, tail_thread, ls)

    # targets: next token of the same thread; last content token of a
    # non-tail line -> eot, of the tail (or of a one-line document) -> bos
    n = len(tokens)
    positions = {}
    for i in range(n):
        positions.setdefault(thread[i], []).append(i)
    targets = [-1] * n
    for order in positions.values():
        order.sort(key=lambda i: step[i])
        for a, b in zip(order, order[1:]):
            targets[a] = tokens[b]
    final = {}
    t = 0
    for line in warmup:
        final[t] = (len(line), False); t += 1
    for line in middle:
        final[t] = (len(line), False); t += 1
    if tail is not None:
        final[t] = (len(tail) + 1, True)
    else:
        final[len(warmup) - 1] = (len(warmup[-1]), True)
    for i in range(n):
        last, is_tail = final[thread[i]]
        if step[i] == last:
            targets[i] = bos if is_tail else eot
    return Layout(tokens, targets, rope, thread)


def pack_rows(docs: list[Layout], context: int, stride: int = 256, pad: int = 0):
    """First-fit packing of whole documents into one context row (their
    loader best-fits from a buffer; whole documents only, never cropped).
    Each document's rotary indices are offset to the next multiple of
    `stride` past the previous document's maximum, as in their loader.
    Returns (tokens, targets, rope_idx) lists of length `context` and the
    number of documents packed."""
    tokens, targets, rope = [], [], []
    cursor, used = 0, 0
    for doc in docs:
        if len(tokens) + len(doc.tokens) > context:
            continue
        tokens += doc.tokens; targets += doc.targets
        rope += [r + cursor for r in doc.rope_idx]
        cursor = (max(doc.rope_idx) + cursor) // stride * stride + stride
        used += 1
    n = context - len(tokens)
    return tokens + [pad] * n, targets + [-1] * n, rope + [0] * n, used
