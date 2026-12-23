"""Train the 8k byte-level BPE vocabulary (`tokenizers/base`) from the text
column of a Parquet shard. Structural tokens: <bos>, <sot>, <eol>, <void>
map to bos / sep / eos / pad so `StructuralTokens.from_tokenizer` finds them.

  python -m latlm.tokenizer --train-parquet shard_00000.parquet --output-dir tokenizers/base
"""
from __future__ import annotations

import argparse

BOS, SOT, EOL, VOID = "<bos>", "<sot>", "<eol>", "<void>"


def train_tokenizer(texts, output_dir: str, *, vocab_size: int = 8192, min_frequency: int = 2):
    from tokenizers import Tokenizer, decoders, pre_tokenizers, trainers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(BPE(unk_token=None))
    # No prefix space: leading whitespace is content the lattice must reproduce.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=[BOS, SOT, EOL, VOID],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True))
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token=BOS, sep_token=SOT,
                                   eos_token=EOL, pad_token=VOID)
    fast.save_pretrained(output_dir)
    return fast


def iter_parquet_texts(path: str, limit: int):
    import pyarrow.parquet as pq

    emitted = 0
    parquet = pq.ParquetFile(path)
    for group in range(parquet.num_row_groups):
        for text in parquet.read_row_group(group, columns=["text"])["text"].to_pylist():
            if isinstance(text, str):
                yield text
                emitted += 1
                if emitted >= limit:
                    return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-parquet", required=True)
    parser.add_argument("--output-dir", default="tokenizers/base")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--documents", type=int, default=65536)
    args = parser.parse_args()
    tokenizer = train_tokenizer(iter_parquet_texts(args.train_parquet, args.documents),
                                args.output_dir, vocab_size=args.vocab_size)
    print(f"vocab_size={len(tokenizer)} bos={tokenizer.bos_token_id} sot={tokenizer.sep_token_id} "
          f"eol={tokenizer.eos_token_id} void={tokenizer.pad_token_id} -> {args.output_dir}")


if __name__ == "__main__":
    main()
