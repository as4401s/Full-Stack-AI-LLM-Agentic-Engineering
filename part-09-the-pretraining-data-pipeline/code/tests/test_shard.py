"""Tests for shard.py and budget.py: id width, shard files, round trip, batches, mixing and the data budget."""
import random

import pytest

from budget import bytes_on_disk, shard_count, tokens_for_params
from pipeline_lab.bpe import ByteBPE
from pipeline_lab.shard import END_OF_TEXT, MixedLoader, dtype_for_vocab, get_batch, open_shard_mmap, read_shard, tokenize_documents, write_shards


def test_id_width_follows_the_vocabulary_size():
    assert dtype_for_vocab(65_536) == ("H", 2)
    assert dtype_for_vocab(65_537) == ("I", 4)
    assert dtype_for_vocab(50_257)[1] == 2 and dtype_for_vocab(128_256)[1] == 4


def test_shards_have_the_exact_size_and_read_back_identically(tmp_path):
    ids = list(range(10)) * 7                       # 70 ids
    records = write_shards(ids, tmp_path, "demo", shard_tokens=32)
    assert [r["tokens"] for r in records] == [32, 32, 6]
    assert all(r["bytes"] == 2 * r["tokens"] for r in records)
    back = [i for r in records for i in read_shard(tmp_path / r["file"])]
    assert back == ids


def test_mmap_view_matches_the_file(tmp_path):
    ids = [5, 1000, 65_535, 7]
    (record,) = write_shards(ids, tmp_path, "m", shard_tokens=100)
    mapped, view = open_shard_mmap(tmp_path / record["file"])
    assert list(view) == ids
    view.release()
    mapped.close()


def test_a_value_above_65535_does_not_fit_in_uint16(tmp_path):
    with pytest.raises(OverflowError):
        write_shards([70_000], tmp_path, "bad", shard_tokens=10)


def test_tokenize_puts_an_end_id_after_every_document():
    tok = ByteBPE.train("the cat sat on the mat. " * 20, 270)
    docs = [dict(text="the cat"), dict(text="on the mat")]
    ids = tokenize_documents(tok, docs, end_id=999)
    assert ids.count(999) == 2 and ids[-1] == 999
    assert tok.decode([i for i in ids if i != 999]) == "the caton the mat"


def test_batch_targets_are_the_inputs_moved_one_id_to_the_right():
    ids = list(range(1000))
    x, y = get_batch(ids, block_size=8, batch_size=5, rng=random.Random(0))
    assert len(x) == len(y) == 5 and all(len(row) == 8 for row in x)
    assert all(b == a + 1 for xr, yr in zip(x, y) for a, b in zip(xr, yr))


def test_mixed_loader_follows_the_weights():
    loader = MixedLoader({"web": list(range(500)), "clinical": list(range(500))}, {"web": 0.8, "clinical": 0.2}, block_size=4, batch_size=1, seed=2)
    picks = [loader.next_batch()[0] for _ in range(1000)]
    assert 740 < picks.count("web") < 860


def test_budget_numbers_of_the_lesson():
    tokens = tokens_for_params(50e6)
    assert tokens == 1_000_000_000
    assert bytes_on_disk(tokens, 50_257) == 2_000_000_000 and bytes_on_disk(tokens, 128_256) == 4_000_000_000
    assert shard_count(tokens) == 10 and shard_count(1) == 1
    assert tokens_for_params(70e9) == 1_400_000_000_000
