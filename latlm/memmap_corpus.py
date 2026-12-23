"""Sample lattice windows from a pre-tokenized corpus without loading it.

Tokenizing into RAM caps training at one shard. This
reads the same documents through a memory map, so the corpus can be tens of
gigabytes and dataloader workers share one copy through the page cache. The
sampling interface matches the in-memory corpus, so the trainer does not care
which one it is given.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .lattice import pack_token_lines
from .pretraining import CorpusStats, StructuralTokens


class MemmapLatticeCorpus:
    def __init__(
        self,
        directory: str | Path,
        *,
        rows: int,
        specials: StructuralTokens,
        document_range: tuple[float, float] = (0.0, 1.0),
        reflow: bool = False,
        fixed_block: int | None = None,
    ) -> None:
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text())
        self.rows = rows
        self.specials = specials
        # DEPRECATED, and not a decodable schedule: the width below is
        # ceil(window tokens / rows), so choosing where row 1 ends requires
        # reading rows nobody has written yet. It leaks the future and is
        # kept only to reproduce pre-2026-08-26 runs. Use `fixed_block` for
        # a constant-width control, which needs no look-ahead.
        self.reflow = reflow
        self.fixed_block = fixed_block
        self.meta = meta

        self.tokens = np.memmap(directory / "tokens.bin", dtype=np.uint16, mode="r")
        line_lengths = np.fromfile(directory / "lines.bin", dtype=np.uint32)
        doc_lines = np.fromfile(directory / "docs.bin", dtype=np.uint32)

        # Prefix sums turn "document d, line i" into a slice of the token stream
        # without materialising any of it.
        self.line_offsets = np.zeros(len(line_lengths) + 1, dtype=np.int64)
        np.cumsum(line_lengths, out=self.line_offsets[1:])
        self.doc_offsets = np.zeros(len(doc_lines) + 1, dtype=np.int64)
        np.cumsum(doc_lines, out=self.doc_offsets[1:])
        self.doc_lines = doc_lines

        first = int(document_range[0] * len(doc_lines))
        last = int(document_range[1] * len(doc_lines))
        self.first_document = first
        self.document_count = max(last - first, 1)
        self.stats = CorpusStats(
            documents_seen=int(meta["documents"]),
            documents_kept=self.document_count,
            physical_lines=int(meta["lines"]),
            content_tokens=int(meta["tokens"]),
            truncated_lines=0,
        )

    def __len__(self) -> int:
        return self.document_count

    def _line(self, line_index: int) -> tuple[int, ...]:
        start = self.line_offsets[line_index]
        stop = self.line_offsets[line_index + 1]
        return tuple(int(token) for token in self.tokens[start:stop])

    def sample_packed(self, generator: torch.Generator):
        if self.fixed_block is not None:
            return self._sample_fixed_block(generator)
        index = self.first_document + int(
            torch.randint(self.document_count, (), generator=generator).item()
        )
        line_count = int(self.doc_lines[index])
        height = min(self.rows, line_count)
        max_start = line_count - height
        offset = int(torch.randint(max_start + 1, (), generator=generator).item())
        base = int(self.doc_offsets[index]) + offset
        lines = [self._line(base + row) for row in range(height)]
        if self.reflow:
            stream = [token for line in lines for token in line]
            width = max(1, -(-len(stream) // height))
            lines = [tuple(stream[i : i + width]) for i in range(0, len(stream), width)]
            lines += [()] * (height - len(lines))
        return pack_token_lines(
            lines,
            bos_token_id=self.specials.bos,
            sot_token_id=self.specials.sot,
            eol_token_id=self.specials.eol,
            void_token_id=self.specials.void,
        )

    def _sample_fixed_block(self, generator: torch.Generator):
        """Rows of a constant width, decidable without reading ahead.

        Unlike ``reflow`` (which needs the whole sampled window's token count
        before it can pick a width), the width here is a fixed constant: a
        random offset into a document's raw token stream, ignoring physical
        line boundaries, cut into ``rows`` chunks of exactly
        ``self.fixed_block`` tokens each. Documents shorter than
        ``rows * fixed_block`` tokens are redrawn.
        """

        width = self.fixed_block
        needed = self.rows * width
        while True:
            index = self.first_document + int(
                torch.randint(self.document_count, (), generator=generator).item()
            )
            line_count = int(self.doc_lines[index])
            base = int(self.doc_offsets[index])
            stream = [token for row in range(line_count) for token in self._line(base + row)]
            if len(stream) >= needed:
                break
        max_start = len(stream) - needed
        offset = int(torch.randint(max_start + 1, (), generator=generator).item())
        window = stream[offset : offset + needed]
        lines = [tuple(window[i * width : (i + 1) * width]) for i in range(self.rows)]
        return pack_token_lines(
            lines,
            bos_token_id=self.specials.bos,
            sot_token_id=self.specials.sot,
            eol_token_id=self.specials.eol,
            void_token_id=self.specials.void,
        )
