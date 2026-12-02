"""dedup.py - remove exact copies and near copies of documents (MinHash with locality-sensitive hashing).

What it does
    * exact_key: a fingerprint (SHA-256) of the lower-cased text with squeezed spaces; two pages with the same key are exact copies.
    * word_shingles: the set of all runs of k neighbouring words (k = 3 by default) of a text.
    * jaccard: the share of shingles two sets have in common (shared / all different shingles), a number from 0 to 1.
    * minhash_signature: a short list of numbers for a shingle set. For every one of `num_perm` hash functions it keeps the smallest
      hash value over all shingles. The share of equal positions in two signatures estimates the Jaccard number.
    * lsh_candidate_pairs: cut every signature into bands; two documents that match in a whole band become a candidate pair, so we never
      compare every document with every other one.
    * deduplicate: exact copies first, then near copies; it keeps the first document of every group and says why each other one went.

What it needs
    Only the Python standard library.

What to expect
    With 128 hash functions in 16 bands of 8 rows, two documents with Jaccard 0.9 become candidates with chance 0.9999 and two documents
    with Jaccard 0.5 with chance 0.06 (see candidate_probability). The estimate is close to the exact value, not equal to it.
"""
import hashlib
import random
import re
from collections import defaultdict

MERSENNE = (1 << 61) - 1          # a prime number; hash values are computed modulo this number


def exact_key(text):
    """SHA-256 fingerprint of the text after lower-casing and squeezing white space."""
    return hashlib.sha256(re.sub(r"\s+", " ", text.lower()).strip().encode("utf-8")).hexdigest()


def word_shingles(text, k=3):
    """All runs of k neighbouring words, for example 'the cat sat on' with k = 3 -> {'the cat sat', 'cat sat on'}."""
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a, b):
    """Shared items divided by all different items: |A and B| / |A or B|. Two empty sets count as 0."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def shingle_id(shingle):
    """Turn a shingle (text) into a 61-bit whole number, the same on every run and every computer."""
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big") % MERSENNE


def make_hash_functions(num_perm=128, seed=1):
    """`num_perm` hash functions h(x) = (a * x + b) mod p, with random a (not 0) and b. Each one reorders the shingles differently."""
    rng = random.Random(seed)
    return [(rng.randrange(1, MERSENNE), rng.randrange(0, MERSENNE)) for _ in range(num_perm)]


def minhash_signature(shingles, functions):
    """For every hash function, the smallest hash value over all shingles. An empty set gets the largest possible value."""
    ids = [shingle_id(s) for s in shingles]
    if not ids:
        return [MERSENNE] * len(functions)
    return [min((a * x + b) % MERSENNE for x in ids) for a, b in functions]


def estimated_jaccard(sig_a, sig_b):
    """The share of positions where two signatures agree: an estimate of the Jaccard number."""
    return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)


def candidate_probability(jaccard_value, bands=16, rows=8):
    """Chance that two documents with this Jaccard number match in at least one band: 1 - (1 - s^rows)^bands."""
    return 1 - (1 - jaccard_value ** rows) ** bands


def lsh_candidate_pairs(signatures, bands=16, rows=8):
    """Pairs of document positions whose signatures match in all `rows` positions of at least one band."""
    pairs = set()
    for b in range(bands):
        buckets = defaultdict(list)
        for i, sig in enumerate(signatures):
            buckets[tuple(sig[b * rows:(b + 1) * rows])].append(i)
        for members in buckets.values():
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    pairs.add((members[x], members[y]))
    return pairs


class _Groups:
    """Union-find: documents that are near copies of each other end up in one group."""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)      # the earlier document stays the leader of the group


def deduplicate(docs, k=3, num_perm=128, bands=16, rows=8, threshold=0.8, seed=1):
    """Remove exact copies, then near copies. Returns (kept, removed) where each removed item is (doc, reason).

    docs      list of dicts with 'id' and 'text' (their order decides which copy stays: the first one)
    threshold two candidates count as near copies when their exact Jaccard number is at least this
    """
    kept_exact, removed, seen = [], [], {}
    for doc in docs:
        key = exact_key(doc["text"])
        if key in seen:
            removed.append((doc, f"exact copy of {seen[key]}"))
        else:
            seen[key] = doc["id"]
            kept_exact.append(doc)
    functions = make_hash_functions(num_perm, seed)
    shingle_sets = [word_shingles(d["text"], k) for d in kept_exact]
    signatures = [minhash_signature(s, functions) for s in shingle_sets]
    groups = _Groups(len(kept_exact))
    similar = {}
    for i, j in sorted(lsh_candidate_pairs(signatures, bands, rows)):
        value = jaccard(shingle_sets[i], shingle_sets[j])       # a cheap exact check, only for the few candidate pairs
        if value >= threshold:
            groups.union(i, j)
            similar[(i, j)] = value
    kept = []
    for i, doc in enumerate(kept_exact):
        leader = groups.find(i)
        if leader == i:
            kept.append(doc)
        else:
            value = similar.get((leader, i)) or max((v for (a, b), v in similar.items() if i in (a, b)), default=0.0)
            removed.append((doc, f"near copy of {kept_exact[leader]['id']} (Jaccard {value:.2f})"))
    return kept, removed
