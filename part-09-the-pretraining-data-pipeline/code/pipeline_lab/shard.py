"""shard.py - turn cleaned text into token ids, store them as compact binary shards, and read them back in batches.

What it does
    * dtype_for_vocab: picks the smallest whole-number type that can hold every token id. Ids below 65,536 fit in 2 bytes (uint16).
    * tokenize_documents: cuts every document into ids and puts one end-of-text id after each document.
    * write_shards: writes the id stream to files of at most `shard_tokens` ids each, 2 bytes per id, little-endian.
    * read_shard / open_shard_mmap: read a shard back (copy into memory, or map the file without copying).
    * get_batch: draws random windows of `block_size` ids; the targets are the same windows moved one id to the right.
    * MixedLoader: draws batches from several sources with chosen weights (for example 80% web and 20% clinical notes).

What it needs
    Only the Python standard library.

What to expect
    A shard of N tokens takes exactly 2 x N bytes on disk. Reading it back gives the same ids, and a batch has `batch_size` rows of
    `block_size` ids, with targets[row][t] equal to the id that follows inputs[row][t] in the stream.
"""
import hashlib
import mmap
import random
import sys
from array import array
from pathlib import Path

END_OF_TEXT = "<|endoftext|>"


def dtype_for_vocab(vocab_size):
    """Return (array typecode, bytes per id) for a vocabulary: 'H' (uint16, 2 bytes) up to 65,536 pieces, otherwise 'I' (uint32, 4 bytes)."""
    return ("H", 2) if vocab_size <= 65_536 else ("I", 4)


def tokenize_documents(tokenizer, docs, end_id):
    """One flat list of ids: each document's ids followed by the end-of-text id."""
    stream = []
    for doc in docs:
        stream.extend(tokenizer.encode(doc["text"], allow_special=False))
        stream.append(end_id)
    return stream


def write_shards(ids, out_dir, prefix, shard_tokens, typecode="H"):
    """Write the ids to <out_dir>/<prefix>_000.bin, <prefix>_001.bin, ... and return one record per file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, start in enumerate(range(0, len(ids), shard_tokens)):
        chunk = array(typecode, ids[start:start + shard_tokens])
        if sys.byteorder == "big":                  # keep the files little-endian on every computer
            chunk.byteswap()
        path = out_dir / f"{prefix}_{index:03d}.bin"
        with open(path, "wb") as f:
            chunk.tofile(f)
        records.append({"file": path.name, "tokens": len(chunk), "bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return records


def read_shard(path, typecode="H"):
    """Read a whole shard into memory as an array of ids."""
    data = array(typecode)
    with open(path, "rb") as f:
        data.frombytes(f.read())
    if sys.byteorder == "big":
        data.byteswap()
    return data


def open_shard_mmap(path, typecode="H"):
    """Map a shard into memory without copying it. Returns (map, ids); `ids[i]` reads the i-th id straight from the file.

    Close `ids` first and then the map when you are done. (The file is little-endian; this view assumes a little-endian computer.)
    """
    with open(path, "rb") as f:
        mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return mapped, memoryview(mapped).cast(typecode)


def get_batch(ids, block_size, batch_size, rng):
    """Random windows for training: inputs[row] = ids[s : s + block_size], targets[row] = ids[s + 1 : s + 1 + block_size]."""
    starts = [rng.randrange(0, len(ids) - block_size - 1) for _ in range(batch_size)]
    inputs = [list(ids[s:s + block_size]) for s in starts]
    targets = [list(ids[s + 1:s + 1 + block_size]) for s in starts]
    return inputs, targets


class MixedLoader:
    """Draw batches from several token streams with fixed weights: each batch comes from one stream, picked at random by weight."""

    def __init__(self, sources, weights, block_size, batch_size, seed=0):
        self.names = list(sources)
        self.sources = [sources[n] for n in self.names]
        self.weights = [weights[n] for n in self.names]
        self.block_size, self.batch_size = block_size, batch_size
        self.rng = random.Random(seed)

    def next_batch(self):
        """Return (source name, inputs, targets)."""
        i = self.rng.choices(range(len(self.names)), weights=self.weights)[0]
        x, y = get_batch(self.sources[i], self.block_size, self.batch_size, self.rng)
        return self.names[i], x, y
