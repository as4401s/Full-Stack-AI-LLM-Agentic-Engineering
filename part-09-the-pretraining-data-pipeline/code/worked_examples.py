"""worked_examples.py - reproduces every small number calculated by hand in lesson 9.

What it does
    Recomputes, with the Python standard library only, each calculation we do on a calculator in the video: the common-word share of the
    language check, the symbol ratio of the quality filter, 3-word shingles and the Jaccard number (4 shared out of 8 different = 0.5),
    MinHash with four small hash functions, the chance that LSH makes two documents candidates, the data budget of a 50 million
    parameter model (20 tokens for every parameter), the size of the token files, and the width of an id for three vocabulary sizes.

What it needs
    Only the Python standard library.

What to expect
    Run:  python worked_examples.py
    Every line printed here is a number you can also get on a calculator. The saved output is in data/expected_output/worked_examples.txt.
"""


def language_share():
    """The language check: the share of all common-word hits that belong to the winning language."""
    print("1. LANGUAGE ID: share of common-word hits")
    for label, english, german in (("an English page", 12, 1), ("a mixed page", 5, 4)):
        share = english / (english + german)
        print(f"   {label}: {english} English and {german} German hits -> share {english}/{english + german} = {share:.3f} -> "
              f"{'keep' if share >= 0.65 else 'drop'} (cut-off 0.65)")
    print()


def symbol_ratio():
    """One quality rule: marks (# and ...) divided by words must stay at or below 0.10."""
    print("2. QUALITY FILTER: symbol-to-word ratio")
    for words, marks in ((200, 6), (200, 30)):
        ratio = marks / words
        print(f"   {marks} hash tags and ellipses in {words} words -> {marks}/{words} = {ratio:.2f} -> {'keep' if ratio <= 0.10 else 'drop'} (limit 0.10)")
    print()


def shingles_and_jaccard():
    """3-word shingles of two sentences that differ in one word, and their Jaccard number."""
    print("3. SHINGLES AND JACCARD")
    a = "the nurse booked the visit for monday morning".split()
    b = "the nurse booked the visit for tuesday morning".split()
    sa = {" ".join(a[i:i + 3]) for i in range(len(a) - 2)}
    sb = {" ".join(b[i:i + 3]) for i in range(len(b) - 2)}
    print(f"   {len(a)} words -> {len(sa)} shingles in A and {len(sb)} in B")
    print(f"   shared: {len(sa & sb)}   different in total: {len(sa | sb)}   Jaccard = {len(sa & sb)}/{len(sa | sb)} = {len(sa & sb) / len(sa | sb)}")
    print()


def minhash_by_hand():
    """MinHash: four hash functions h(x) = (a x + b) mod 11 on the shingle ids 1 to 8."""
    print("4. MINHASH WITH FOUR HASH FUNCTIONS")
    set_a, set_b = {1, 2, 3, 4, 5, 6}, {1, 2, 3, 4, 7, 8}
    signature_a, signature_b = [], []
    for n, (a, b) in enumerate([(3, 1), (5, 2), (7, 3), (2, 5)], 1):
        h = {i: (a * i + b) % 11 for i in range(1, 9)}
        signature_a.append(min(h[i] for i in set_a))
        signature_b.append(min(h[i] for i in set_b))
        print(f"   h{n}(x) = ({a}x + {b}) mod 11: minimum over A = {signature_a[-1]}, over B = {signature_b[-1]}")
    agree = sum(x == y for x, y in zip(signature_a, signature_b))
    print(f"   signature A = {tuple(signature_a)}, signature B = {tuple(signature_b)}: {agree} of 4 places agree -> estimate {agree / 4}")
    print()


def lsh_chance():
    """LSH: 16 bands of 8 rows. Chance of at least one matching band = 1 - (1 - s^8)^16."""
    print("5. LSH: chance that two documents become candidates")
    s = 0.5
    print(f"   Jaccard {s}: s^8 = {s ** 8:.6f}; (1 - s^8)^16 = {(1 - s ** 8) ** 16:.4f}; chance = {1 - (1 - s ** 8) ** 16:.4f}")
    s = 0.9
    print(f"   Jaccard {s}: s^8 = {s ** 8:.4f}; (1 - s^8)^16 = {(1 - s ** 8) ** 16:.6f}; chance = {1 - (1 - s ** 8) ** 16:.4f}")
    print(f"   the curve rises steeply near (1/16)^(1/8) = {(1 / 16) ** (1 / 8):.3f}")
    print()


def data_budget():
    """The data budget of a 50 million parameter model, and a check with the Chinchilla numbers."""
    print("6. HOW MUCH DATA? 20 tokens for every parameter")
    params = 50_000_000
    tokens = 20 * params
    print(f"   {params:,} parameters x 20 = {tokens:,} tokens")
    print(f"   2 bytes per id: {tokens * 2:,} bytes = {tokens * 2 / 1e9:.0f} GB;   8 bytes per id: {tokens * 8 / 1e9:.0f} GB")
    print(f"   shards of 100,000,000 tokens: {tokens // 100_000_000}; each shard takes {100_000_000 * 2 / 1e6:.0f} MB")
    print(f"   check: Chinchilla had 70 billion parameters: 70e9 x 20 = {70e9 * 20 / 1e12:.1f} trillion tokens (the paper used about 1.4 trillion)")
    print(f"   Llama 3 8B: about 15 trillion tokens / 8 billion parameters = {15e12 / 8e9:,.0f} tokens per parameter")
    print()


def id_width():
    """Whole numbers below 2^16 fit in 2 bytes; the vocabulary size decides the width of an id."""
    print("7. WIDTH OF AN ID")
    print(f"   2^16 = {2 ** 16:,}")
    for name, vocab in (("our lab tokenizer", 1_025), ("GPT-2", 50_257), ("Llama 3", 128_256)):
        print(f"   {name}: {vocab:,} ids -> {'fits in 2 bytes' if vocab <= 2 ** 16 else 'needs 4 bytes'}")
    print()


def main():
    language_share()
    symbol_ratio()
    shingles_and_jaccard()
    minhash_by_hand()
    lsh_chance()
    data_budget()
    id_width()


if __name__ == "__main__":
    main()
