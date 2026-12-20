"""data.py - read the token shards from lesson 9 and hand out training and validation batches.

What it does
    * load_streams reads the shard files (2 bytes per id, little-endian) into one stream of ids per source: "web" and "clinical".
    * split_stream holds back the last 10% of every stream as validation text, which the model never trains on.
    * Batcher draws training batches: pick a source at random (80% web, 20% clinical, as in lesson 9), then pick random windows of
      block_size ids. The targets are the same windows moved one id to the right: the id that follows each position.
    * Batcher.validation_batches lists fixed windows of the held-out text, so every evaluation reads exactly the same windows.
    * The random state of the batcher can be saved and restored, so a run that stops and resumes continues with the same batches.

What it needs
    NumPy and PyTorch.

What to expect
    The lab shards hold 4,470 web ids and 2,949 clinical ids (7,419 in all). After the split the model trains on 6,677 ids and is
    checked on 742. That is tiny: it is a model of 270,976 learned numbers reading far fewer ids than the 20-per-parameter rule asks for.
"""
from pathlib import Path

import numpy as np
import torch

SHARD_FILES = {"web": ["web_000.bin", "web_001.bin"], "clinical": ["clinical_000.bin"]}
SOURCE_WEIGHTS = {"web": 0.8, "clinical": 0.2}              # the mixture of lesson 9: 80% web pages, 20% clinic notes


def load_streams(shard_dir):
    """Read every shard of every source and join the shards of a source into one stream: {name: int64 array of ids}."""
    streams = {}
    for name, files in SHARD_FILES.items():
        parts = [np.fromfile(Path(shard_dir) / f, dtype="<u2") for f in files]   # 2-byte little-endian ids
        streams[name] = np.concatenate(parts).astype(np.int64)
    return streams


def split_stream(ids, val_fraction=0.1):
    """Cut a stream into (training part, validation part): the last val_fraction of the ids is held back."""
    cut = int(len(ids) * (1 - val_fraction))
    return ids[:cut], ids[cut:]


class Batcher:
    """Draws batches of (inputs, targets) from the training streams and lists fixed batches from the validation streams."""

    def __init__(self, streams, block_size, micro_batch, seed=0, weights=None, val_fraction=0.1):
        self.block_size, self.micro_batch = block_size, micro_batch
        self.weights = weights or SOURCE_WEIGHTS
        self.names = list(streams)
        split = {name: split_stream(ids, val_fraction) for name, ids in streams.items()}
        self.train = {name: s[0] for name, s in split.items()}
        self.val = {name: s[1] for name, s in split.items()}
        self.rng = np.random.default_rng(seed)                  # the one source of randomness for batches

    def train_tokens(self):
        """How many ids the model is allowed to train on."""
        return sum(len(v) for v in self.train.values())

    def val_tokens(self):
        """How many ids are held back for validation."""
        return sum(len(v) for v in self.val.values())

    def get_batch(self):
        """One training batch (inputs, targets), each of shape (micro_batch, block_size)."""
        name = self.rng.choice(self.names, p=[self.weights[n] for n in self.names])    # pick a source by weight
        stream = self.train[name]
        starts = self.rng.integers(0, len(stream) - self.block_size - 1, size=self.micro_batch)   # random window starts
        x = np.stack([stream[s:s + self.block_size] for s in starts])
        y = np.stack([stream[s + 1:s + 1 + self.block_size] for s in starts])        # the id that follows each position
        return torch.from_numpy(x), torch.from_numpy(y)

    def fixed_windows(self, split):
        """Windows that cover a split (train or val) from the start, half a window apart: {source: (inputs, targets)}."""
        data = self.train if split == "train" else self.val
        out = {}
        stride = max(1, self.block_size // 2)
        for name, stream in data.items():
            starts = range(0, len(stream) - self.block_size - 1, stride)
            x = np.stack([stream[s:s + self.block_size] for s in starts])
            y = np.stack([stream[s + 1:s + 1 + self.block_size] for s in starts])
            out[name] = (torch.from_numpy(x), torch.from_numpy(y))
        return out

    def state(self):
        """The random state of the batcher (kept in a checkpoint so a resumed run draws the same batches)."""
        return self.rng.bit_generator.state

    def set_state(self, state):
        """Put a saved random state back."""
        self.rng.bit_generator.state = state
