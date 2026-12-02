"""Demo 7 - how much data? The budget for a 50 million parameter model, and how it compares with famous runs.

What it does: applies the rule "about 20 tokens for every parameter" (Chinchilla) to our 50 million parameter model, computes the files'
size for 2-byte and 8-byte ids, the number of 100-million-token shards and the share of a 10-billion-token sample, then lists the
tokens-per-parameter ratio of some published models.
What it needs: only the Python standard library.
What to expect: 1,000,000,000 tokens, 2 GB as uint16 (8 GB as 8-byte ids), 10 shards, one tenth of a 10-billion-token sample;
Chinchilla itself used 70 billion parameters and 1.4 trillion tokens (ratio 20).
Run it: python -m demos.d07_data_budget
"""
from budget import bytes_on_disk, shard_count, tokens_for_params
from pipeline_lab.report import run_and_save, save_results

PUBLISHED = [        # (name, parameters, training tokens) as reported by the authors
    ("Chinchilla (2022)", 70e9, 1.4e12),
    ("Gopher (2021)", 280e9, 300e9),
    ("GPT-3 (2020)", 175e9, 300e9),
    ("Llama 3 8B (2024, 'more than 15 trillion')", 8e9, 15e12),
]


def main():
    params = 50e6
    tokens = tokens_for_params(params)
    print(f"our model: {params:,.0f} parameters x 20 tokens per parameter = {tokens:,} tokens")
    print(f"token files, 2 bytes per id: {bytes_on_disk(tokens, 50_257) / 1e9:.1f} GB; with 8 bytes per id: {tokens * 8 / 1e9:.1f} GB")
    print(f"shards of 100,000,000 tokens: {shard_count(tokens)}")
    print(f"a 10-billion-token sample holds {10e9 / tokens:.0f} times that: we would use {tokens / 10e9:.0%} of it")
    print("\nvocabulary size decides the width of an id:")
    for name, vocab in (("our lab tokenizer", 1_025), ("GPT-2", 50_257), ("Llama 3", 128_256)):
        width = 2 if vocab <= 65_536 else 4
        print(f"  {name:18s} {vocab:>8,} ids -> {width} bytes each")
    print("\ntokens per parameter in published runs:")
    ratios = {}
    for name, p, t in PUBLISHED:
        ratios[name] = t / p
        print(f"  {name:45s} {p / 1e9:6.0f} B parameters, {t / 1e12:6.2f} T tokens -> {t / p:7.1f} tokens per parameter")
    save_results("d07_data_budget", {"params": params, "tokens": tokens, "bytes_uint16": bytes_on_disk(tokens, 50_257), "bytes_int64": tokens * 8,
                                     "shards": shard_count(tokens), "ratios": ratios})


if __name__ == "__main__":
    run_and_save("d07_data_budget", main)
