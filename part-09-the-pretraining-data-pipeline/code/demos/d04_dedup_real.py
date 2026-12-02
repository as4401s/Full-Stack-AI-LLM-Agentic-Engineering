"""Demo 4 - de-duplication on the invented crawl: exact copies, near copies, and what survives.

What it does: takes the 48 pages that pass language ID and the quality filter, finds exact copies with a fingerprint, finds near copies
with MinHash and LSH, and compares the MinHash estimate with the exact Jaccard number for every near copy. It also reports the most
similar pair among the pages that stay.
What it needs: only the Python standard library.
What to expect: 10 exact copies and 8 near copies are found (Jaccard 0.91 to 0.94, estimates within about 0.1); LSH compares only a few
dozen of the 1,128 possible pairs; the most similar pair among the 30 pages that stay has Jaccard far below 0.8.
Run it: python -m demos.d04_dedup_real
"""
from pipeline_lab.clean import clean_lines, keep_language, quality_failures
from pipeline_lab.dedup import (deduplicate, estimated_jaccard, exact_key, jaccard, lsh_candidate_pairs, make_hash_functions, minhash_signature,
                                word_shingles)
from pipeline_lab.pipeline import DATA_DIR, read_jsonl
from pipeline_lab.report import run_and_save, save_results


def main():
    pages = read_jsonl(DATA_DIR / "mini_web.jsonl")
    ready = []
    for p in pages:
        text = clean_lines(p["text"])
        if keep_language(p["text"]) and not quality_failures(text):
            ready.append(dict(p, text=text))
    print(f"{len(ready)} pages enter de-duplication")
    kept, removed = deduplicate(ready)
    exact = [(d, why) for d, why in removed if why.startswith("exact")]
    near = [(d, why) for d, why in removed if why.startswith("near")]
    print(f"exact copies (same fingerprint): {len(exact)}")
    for d, why in exact[:3]:
        print(f"  {d['id']}: {why}   fingerprint {exact_key(d['text'])[:12]}...")
    print(f"near copies (MinHash + LSH, exact Jaccard at least 0.8): {len(near)}")
    functions = make_hash_functions(128, 1)
    by_id = {d["id"]: d for d in ready}
    errors = []
    for d, why in near:
        leader = why.split("copy of ")[1].split(" ")[0]
        a, b = word_shingles(by_id[leader]["text"]), word_shingles(d["text"])
        exact_j = jaccard(a, b)
        est = estimated_jaccard(minhash_signature(a, functions), minhash_signature(b, functions))
        errors.append(abs(est - exact_j))
        print(f"  {d['id']} vs {leader}: shingles {len(a)} and {len(b)}, Jaccard {exact_j:.3f}, MinHash estimate {est:.3f}")
    print(f"largest estimate error {max(errors):.3f}, average {sum(errors) / len(errors):.3f}")
    unique = list({exact_key(d["text"]): d for d in reversed(ready)}.values())      # one page for every different text
    sets = [word_shingles(d["text"]) for d in unique]
    sigs = [minhash_signature(s, functions) for s in sets]
    candidates = lsh_candidate_pairs(sigs)
    possible = len(unique) * (len(unique) - 1) // 2
    print(f"\nLSH looked at {len(candidates)} candidate pairs instead of all {possible:,} pairs of the {len(unique)} different pages")
    kept_sets = [word_shingles(d["text"]) for d in kept]
    best = max(((jaccard(kept_sets[i], kept_sets[j]), i, j) for i in range(len(kept)) for j in range(i + 1, len(kept))))
    print(f"most similar pair among the {len(kept)} pages that stay: {kept[best[1]]['id']} and {kept[best[2]]['id']}, Jaccard {best[0]:.3f}")
    save_results("d04_dedup_real", {"entering": len(ready), "exact": len(exact), "near": len(near), "kept": len(kept), "candidates": len(candidates),
                                    "possible_pairs": possible, "max_error": max(errors), "mean_error": sum(errors) / len(errors),
                                    "most_similar_kept": best[0]})


if __name__ == "__main__":
    run_and_save("d04_dedup_real", main)
