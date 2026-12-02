"""Tests for dedup.py: fingerprints, shingles, Jaccard, MinHash, LSH and the whole de-duplication."""
from pipeline_lab.dedup import (candidate_probability, deduplicate, estimated_jaccard, exact_key, jaccard, lsh_candidate_pairs, make_hash_functions,
                                minhash_signature, word_shingles)

A = "the nurse booked the visit for monday morning"
B = "the nurse booked the visit for tuesday morning"


def test_exact_key_ignores_case_and_spacing_only():
    assert exact_key("The  fox.") == exact_key("the fox.")
    assert exact_key("the fox") != exact_key("the fox.")


def test_shingles_and_jaccard_of_the_hand_example():
    sa, sb = word_shingles(A), word_shingles(B)
    assert len(sa) == len(sb) == 6
    assert len(sa & sb) == 4 and len(sa | sb) == 8
    assert jaccard(sa, sb) == 0.5
    assert jaccard(set(), set()) == 0.0


def test_minhash_estimate_is_close_to_the_exact_value():
    functions = make_hash_functions(256, seed=3)
    text_a = " ".join(f"word{i}" for i in range(200))
    text_b = " ".join(f"word{i}" if i % 10 else f"other{i}" for i in range(200))
    sa, sb = word_shingles(text_a), word_shingles(text_b)
    estimate = estimated_jaccard(minhash_signature(sa, functions), minhash_signature(sb, functions))
    assert abs(estimate - jaccard(sa, sb)) < 0.1


def test_identical_sets_have_identical_signatures():
    functions = make_hash_functions(32)
    assert minhash_signature(word_shingles(A), functions) == minhash_signature(word_shingles(A), functions)


def test_candidate_probability_formula():
    assert abs(candidate_probability(0.5) - 0.0607) < 5e-5
    assert abs(candidate_probability(0.9) - 0.9999) < 5e-5
    assert candidate_probability(0.0) == 0.0 and candidate_probability(1.0) == 1.0


def test_lsh_finds_near_copies_and_skips_different_texts():
    functions = make_hash_functions(128, 1)
    base = " ".join(f"alpha{i}" for i in range(100))
    near = base.replace("alpha50", "changed")
    far = " ".join(f"beta{i}" for i in range(100))
    sigs = [minhash_signature(word_shingles(t), functions) for t in (base, near, far)]
    assert lsh_candidate_pairs(sigs) == {(0, 1)}


def test_deduplicate_keeps_the_first_of_each_group():
    base = " ".join(f"alpha{i}" for i in range(100))
    docs = [dict(id="a", text=base), dict(id="b", text=base.upper()), dict(id="c", text=base.replace("alpha50", "changed")),
            dict(id="d", text=" ".join(f"beta{i}" for i in range(100)))]
    kept, removed = deduplicate(docs)
    assert [d["id"] for d in kept] == ["a", "d"]
    assert [d["id"] for d, _ in removed] == ["b", "c"]
    assert removed[0][1].startswith("exact copy of a") and removed[1][1].startswith("near copy of a")
