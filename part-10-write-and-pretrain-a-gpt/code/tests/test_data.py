"""Tests for data.py: the lesson 9 shards, the train/validation split and the batches."""
import numpy as np
import pytest

from gpt_lab.data import Batcher, load_streams, split_stream
from gpt_lab.train import SHARD_DIR


@pytest.fixture(scope="module")
def streams():
    return load_streams(SHARD_DIR)


def test_shard_sizes_match_lesson_9(streams):
    assert len(streams["web"]) == 4470 and len(streams["clinical"]) == 2949
    assert max(s.max() for s in streams.values()) == 1024            # the end-of-text id is the largest id


def test_split_holds_back_the_last_tenth():
    train, val = split_stream(np.arange(100))
    assert len(train) == 90 and len(val) == 10 and val[0] == 90


def test_lab_split_sizes(streams):
    b = Batcher(streams, block_size=64, micro_batch=8)
    assert (b.train_tokens(), b.val_tokens()) == (6677, 742)


def test_targets_are_inputs_moved_one_id_to_the_right(streams):
    b = Batcher(streams, block_size=16, micro_batch=4, seed=1)
    x, y = b.get_batch()
    assert x.shape == y.shape == (4, 16)
    assert (x[:, 1:] == y[:, :-1]).all()


def test_same_seed_same_batches_and_state_restore(streams):
    a, b = Batcher(streams, 16, 4, seed=5), Batcher(streams, 16, 4, seed=5)
    assert (a.get_batch()[0] == b.get_batch()[0]).all()
    saved = a.state()
    first = a.get_batch()[0]
    a.set_state(saved)                                                # rewind
    assert (a.get_batch()[0] == first).all()


def test_validation_windows_never_touch_training_ids(streams):
    b = Batcher(streams, 16, 4)
    for name in streams:
        assert (b.val[name] == streams[name][len(b.train[name]):]).all()
