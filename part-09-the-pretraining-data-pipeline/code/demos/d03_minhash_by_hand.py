"""Demo 3 - MinHash by hand: two near-identical sentences, 3-word shingles, Jaccard 0.5, four small hash functions.

What it does: cuts two sentences that differ in one word into 3-word shingles, counts shared and different shingles (Jaccard), gives every
shingle a number from 1 to 8, applies four tiny hash functions h(x) = (a x + b) mod 11, keeps the minimum for each sentence, and compares.
Then it repeats the estimate with 128 hash functions and prints the chance that two documents with a given Jaccard number become LSH candidates.
What it needs: only the Python standard library.
What to expect: 6 shingles in each sentence, 4 shared, 8 different, Jaccard 0.5; signatures (2, 0, 1, 0) and (0, 0, 2, 0) agree in 2 of 4
places, an estimate of 0.5; with 128 hash functions the estimate is close to 0.5 (not exactly equal); the candidate chance is 0.06 at
Jaccard 0.5 and 0.9999 at 0.9.
Run it: python -m demos.d03_minhash_by_hand
"""
from pipeline_lab.dedup import candidate_probability, estimated_jaccard, jaccard, make_hash_functions, minhash_signature, word_shingles
from pipeline_lab.report import run_and_save, save_results

SENTENCE_A = "the nurse booked the visit for monday morning"
SENTENCE_B = "the nurse booked the visit for tuesday morning"
SMALL_FUNCTIONS = [(3, 1), (5, 2), (7, 3), (2, 5)]       # h(x) = (a x + b) mod 11, small enough for a calculator
PRIME = 11


def ordered_shingles(sentence, k=3):
    """The shingles of a sentence in reading order."""
    words = sentence.split()
    return [" ".join(words[i:i + k]) for i in range(len(words) - k + 1)]


def main():
    a_list, b_list = ordered_shingles(SENTENCE_A), ordered_shingles(SENTENCE_B)
    print(f"A: {SENTENCE_A}\nB: {SENTENCE_B}\n")
    ids = {}
    for s in a_list + b_list:
        ids.setdefault(s, len(ids) + 1)
    print("3-word shingles (id: shingle), A first, then the new ones from B:")
    for s, i in ids.items():
        print(f"  {i}: {s}")
    set_a, set_b = {ids[s] for s in a_list}, {ids[s] for s in b_list}
    shared, union = sorted(set_a & set_b), sorted(set_a | set_b)
    print(f"\nA = {sorted(set_a)}   B = {sorted(set_b)}")
    print(f"shared: {shared} = {len(shared)}   different in total: {union} = {len(union)}")
    print(f"Jaccard = {len(shared)} / {len(union)} = {len(shared) / len(union)}")
    print("\nfour hash functions h(x) = (a x + b) mod 11 on the ids 1 to 8:")
    signature_a, signature_b = [], []
    for n, (a, b) in enumerate(SMALL_FUNCTIONS, 1):
        values = {i: (a * i + b) % PRIME for i in range(1, 9)}
        min_a, min_b = min(values[i] for i in set_a), min(values[i] for i in set_b)
        signature_a.append(min_a), signature_b.append(min_b)
        print(f"  h{n}(x) = ({a}x + {b}) mod 11: " + " ".join(f"{i}->{v}" for i, v in values.items()) + f"   min A = {min_a}, min B = {min_b}  {'same' if min_a == min_b else 'different'}")
    agree = sum(1 for x, y in zip(signature_a, signature_b) if x == y)
    print(f"signature A = {tuple(signature_a)}   signature B = {tuple(signature_b)}")
    print(f"they agree in {agree} of {len(signature_a)} places: estimate {agree / len(signature_a)}")
    functions = make_hash_functions(128, seed=1)
    sig_a, sig_b = minhash_signature(word_shingles(SENTENCE_A), functions), minhash_signature(word_shingles(SENTENCE_B), functions)
    estimate128 = estimated_jaccard(sig_a, sig_b)
    print(f"\nwith 128 hash functions: {sum(1 for x, y in zip(sig_a, sig_b) if x == y)} of 128 places agree, estimate {estimate128:.3f} (exact value {jaccard(word_shingles(SENTENCE_A), word_shingles(SENTENCE_B))})")
    print("\nchance that two documents become candidates (16 bands of 8 rows):")
    table = {}
    for s in (0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
        table[s] = candidate_probability(s)
        print(f"  Jaccard {s:.2f} -> {table[s]:.4f}")
    save_results("d03_minhash_by_hand", {"shingles": len(ids), "shared": len(shared), "union": len(union), "signature_a": signature_a,
                                         "signature_b": signature_b, "estimate4": agree / 4, "estimate128": estimate128, "candidate_chance": table})


if __name__ == "__main__":
    run_and_save("d03_minhash_by_hand", main)
