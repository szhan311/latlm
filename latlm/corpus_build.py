"""Pre-tokenize ClimbMix shards into a memory-mappable lattice corpus.

Training currently re-tokenizes every shard into RAM, which caps the corpus at
one shard and makes the data budget the binding constraint on model size. This
writes the token stream once, in a layout that keeps the line structure the
lattice needs:

    tokens.bin   uint16, every line's tokens concatenated
    lines.bin    uint32, the length of each line
    docs.bin     uint32, the number of lines in each document

Sampling a lattice window is then two slices into a memmap, so the corpus can
be far larger than memory and workers share one copy through the page cache.

  python -m latlm.corpus_build --shards data/climbmix \
      --output data/tokenized --workers 16
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_TOKENIZER = None


def _tokenizer(name: str):
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(
            name, local_files_only=True, trust_remote_code=True
        )
    return _TOKENIZER


# A sentence ends at . ! or ? followed by whitespace and an opening quote,
# bracket or capital letter. Deliberately simple: abbreviations ("Dr. Smith")
# will occasionally split, and that is a property of the unit under test.
_SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\'(\[])')


_ABBREVIATIONS = ("mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "vs.", "etc.",
                  "e.g.", "i.e.", "jr.", "sr.", "no.", "inc.", "ltd.", "co.", "fig.")


def _split_sentences(line: str) -> list[str]:
    parts = [part for part in _SENTENCE_END.split(line) if part.strip()]
    merged: list[str] = []
    for part in parts:
        # Re-join a split after a common abbreviation ("Dr." + "Smith ...").
        if merged and merged[-1].split()[-1].lower() in _ABBREVIATIONS:
            merged[-1] = merged[-1] + " " + part
        else:
            merged.append(part)
    return merged


def encode_shard(
    path: str, tokenizer_name: str, max_line_tokens: int, min_lines: int,
    split_sentences: bool = False, wrap: bool = False, min_tokens: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    tokenizer = _tokenizer(tokenizer_name)
    tokens: list[np.ndarray] = []
    line_lengths: list[int] = []
    doc_lines: list[int] = []
    doc_ids: list[int] = []
    table = pq.read_table(path, columns=["text"])
    for row_index, text in enumerate(table.column("text").to_pylist()):
        if not isinstance(text, str):
            continue
        physical_lines = [line for line in text.splitlines() if line.strip()]
        # Admission is decided on physical lines, before any unit-specific
        # re-cutting, so a lines corpus and a sentence corpus built from the
        # same shards admit the same documents -- splitting into sentences
        # only ever adds rows, so this cannot make a qualifying document fail.
        if len(physical_lines) < min_lines:
            continue
        if min_tokens:
            # Same rule: counted on the physical lines, so every unit admits
            # the same documents. (The unit's own encoding can differ by a
            # few tokens at split points, which must not decide admission.)
            physical_total = sum(
                len(ids) for ids in tokenizer(physical_lines, add_special_tokens=False)["input_ids"]
            )
            if physical_total < min_tokens:
                continue
        lines = physical_lines
        if split_sentences:
            # Rows are sentences: split each physical line at sentence ends;
            # headings and list items without terminal punctuation stay whole.
            lines = [sentence for line in lines for sentence in _split_sentences(line)]
        encoded = tokenizer(lines, add_special_tokens=False)["input_ids"]
        kept = 0
        for ids in encoded:
            if not ids:
                continue
            if wrap:
                # A row longer than the cap continues on the next row instead of
                # being cut: lossless, so units built from the same shards see
                # the same text. Truncation dropped 23% of physical-line rows
                # and 24% of their content.
                pieces = [ids[i : i + max_line_tokens] for i in range(0, len(ids), max_line_tokens)]
            else:
                pieces = [ids[:max_line_tokens]]
            for piece in pieces:
                tokens.append(np.asarray(piece, dtype=np.uint16))
                line_lengths.append(len(piece))
                kept += 1
        if kept < min_lines:
            # Roll back a document that lost too many lines to truncation.
            for _ in range(kept):
                tokens.pop()
                line_lengths.pop()
            continue
        doc_lines.append(kept)
        doc_ids.append(row_index)
    if not tokens:
        return (
            np.zeros(0, dtype=np.uint16),
            np.zeros(0, dtype=np.uint32),
            np.zeros(0, dtype=np.uint32),
            np.zeros(0, dtype=np.uint32),
        )
    return (
        np.concatenate(tokens),
        np.asarray(line_lengths, dtype=np.uint32),
        np.asarray(doc_lines, dtype=np.uint32),
        np.asarray(doc_ids, dtype=np.uint32),
    )


def build(
    shards: list[str], output: str, tokenizer_name: str, max_line_tokens: int,
    min_lines: int, workers: int, append: bool = False, split_sentences: bool = False,
    wrap: bool = False, min_tokens: int = 0,
) -> dict:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    meta_path = destination / "meta.json"
    # Appending keeps the offsets of everything already written valid, so a
    # corpus can grow without re-tokenizing what is already there.
    resume = append and meta_path.exists()
    mode = "ab" if resume else "wb"
    totals = (
        {k: json.loads(meta_path.read_text())[k]
         for k in ("tokens", "lines", "documents", "shards")}
        if resume
        else {"tokens": 0, "lines": 0, "documents": 0, "shards": 0}
    )
    token_file = open(destination / "tokens.bin", mode)
    line_file = open(destination / "lines.bin", mode)
    doc_file = open(destination / "docs.bin", mode)
    # Source row index of every kept document: an audit trail so two renderings
    # of the same shards can be checked to hold the same documents in the same
    # order (latlm.inspect_units --compare). Ignored by the readers.
    id_file = open(destination / "doc_ids.bin", mode)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(encode_shard, shard, tokenizer_name, max_line_tokens, min_lines,
                        split_sentences, wrap, min_tokens)
            for shard in shards
        ]
        for index, future in enumerate(futures):
            tokens, lines, docs, ids = future.result()
            token_file.write(tokens.tobytes())
            line_file.write(lines.tobytes())
            doc_file.write(docs.tobytes())
            id_file.write(ids.tobytes())
            totals["tokens"] += int(tokens.size)
            totals["lines"] += int(lines.size)
            totals["documents"] += int(docs.size)
            totals["shards"] += 1
            if (index + 1) % 8 == 0 or index + 1 == len(futures):
                print(json.dumps({"shards_done": index + 1, **totals}), flush=True)
    token_file.close()
    line_file.close()
    doc_file.close()
    id_file.close()

    meta = {
        "tokenizer": tokenizer_name,
        "max_line_tokens": max_line_tokens,
        "min_lines": min_lines,
        "split_sentences": split_sentences,
        "wrap": wrap,
        "min_tokens": min_tokens,
        **totals,
    }
    with (destination / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    print(json.dumps({"output": str(destination), **meta}), flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", default="data/climbmix")
    parser.add_argument("--output", default="data/tokenized")
    parser.add_argument("--tokenizer-name", default="tokenizers/base")
    parser.add_argument("--max-line-tokens", type=int, default=64)
    parser.add_argument("--min-lines", type=int, default=6)
    parser.add_argument("--limit-shards", type=int, default=0)
    parser.add_argument("--skip-shards", type=int, default=0)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--split-sentences", action="store_true",
                        help="rows are sentences (split physical lines at sentence ends)")
    parser.add_argument("--wrap", action="store_true",
                        help="continue rows longer than --max-line-tokens on the next row instead of truncating")
    parser.add_argument("--min-tokens", type=int, default=0,
                        help="drop documents with fewer content tokens (counted on physical lines)")
    args = parser.parse_args()

    shards = sorted(str(p) for p in Path(args.shards).glob("*.parquet"))
    shards = shards[args.skip_shards :]
    if args.limit_shards:
        shards = shards[: args.limit_shards]
    if not shards:
        raise SystemExit(f"no parquet shards under {args.shards}")
    print(json.dumps({"shards": len(shards)}), flush=True)
    build(
        shards, args.output, args.tokenizer_name, args.max_line_tokens,
        args.min_lines, args.workers, args.append, args.split_sentences,
        args.wrap, args.min_tokens,
    )


if __name__ == "__main__":
    main()
