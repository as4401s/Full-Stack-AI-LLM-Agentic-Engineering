"""budget.py - how much data does a model need, and what does it take on disk? (the data-budget calculator)

What it does
    * tokens_for_params: tokens for a compute-balanced training run = tokens_per_param x parameters. The Chinchilla paper (2022)
      measured about 20 tokens for every parameter.
    * bytes_on_disk: tokens x bytes per id (2 for a vocabulary below 65,536, otherwise 4).
    * shard_count: how many shard files of a given size the tokens need.
    * a command line: give the number of parameters and read the budget.

What it needs
    Only the Python standard library.

What to expect
    Run:  python budget.py --params 50e6
    For a 50 million parameter model it prints 1,000,000,000 tokens (a billion), 2 GB as uint16 (8 GB if every id used 8 bytes) and
    10 shards of 100 million tokens. Add --vocab 128256 to see why a very large vocabulary needs 4 bytes for every id.
"""
import argparse
import math

TOKENS_PER_PARAM = 20          # Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022)


def tokens_for_params(params, tokens_per_param=TOKENS_PER_PARAM):
    """Training tokens for a model with `params` learned numbers."""
    return round(params * tokens_per_param)


def bytes_per_id(vocab_size):
    """2 bytes (uint16) when every id is below 65,536, otherwise 4 bytes (uint32)."""
    return 2 if vocab_size <= 65_536 else 4


def bytes_on_disk(tokens, vocab_size=50_257):
    """Size of the token files in bytes (the default vocabulary is GPT-2's 50,257 pieces)."""
    return tokens * bytes_per_id(vocab_size)


def shard_count(tokens, shard_tokens=100_000_000):
    """Number of shard files (the last one may be smaller)."""
    return math.ceil(tokens / shard_tokens)


def main():
    parser = argparse.ArgumentParser(description="data budget for a pretraining run")
    parser.add_argument("--params", type=float, default=50e6, help="learned numbers in the model, e.g. 50e6")
    parser.add_argument("--vocab", type=int, default=50_257, help="vocabulary size of the tokenizer")
    parser.add_argument("--ratio", type=float, default=TOKENS_PER_PARAM, help="tokens per parameter")
    parser.add_argument("--shard", type=int, default=100_000_000, help="tokens per shard file")
    args = parser.parse_args()
    tokens = tokens_for_params(args.params, args.ratio)
    width = bytes_per_id(args.vocab)
    print(f"model: {args.params:,.0f} parameters, vocabulary {args.vocab:,} pieces")
    print(f"tokens for the run: {args.ratio:g} x {args.params:,.0f} = {tokens:,}")
    print(f"each id takes {width} bytes ({'uint16' if width == 2 else 'uint32'}), so the token files take {bytes_on_disk(tokens, args.vocab) / 1e9:.1f} GB")
    print(f"if every id used 8 bytes the files would take {tokens * 8 / 1e9:.1f} GB")
    print(f"shards of {args.shard:,} tokens: {shard_count(tokens, args.shard)}")


if __name__ == "__main__":
    main()
