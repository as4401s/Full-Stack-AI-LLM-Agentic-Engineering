"""kv_cache.py - the KV cache (the stenographer's notes) and the memory formula.

What it does
    KVCache keeps, for every block, the keys and values of every token seen so far, so each new token only has to compute its own.
    kv_cache_bytes() is the memory formula of the lesson: 2 x blocks x key-value heads x head size x tokens x bytes.

What it needs
    NumPy.

What to expect
    The bytes the cache really holds (nbytes_used) always equal what the formula says.
"""
import numpy as np


def kv_cache_bytes(layers, kv_heads, head_dim, seq_len, batch=1, bytes_per=2):
    """Memory of a KV cache in bytes. The first 2 counts one key and one value for every token, head and block."""
    return 2 * layers * kv_heads * head_dim * seq_len * batch * bytes_per


class KVCache:
    """Saved keys and values of one conversation, one slot per block, filled from the left."""

    def __init__(self, layers, heads, head_dim, max_len, dtype=np.float32):
        self.keys = np.zeros((layers, max_len, heads, head_dim), dtype=dtype)      # one key per token, head and block
        self.values = np.zeros((layers, max_len, heads, head_dim), dtype=dtype)    # one value per token, head and block
        self.length = 0                                                            # how many tokens are saved so far
        self.layers, self.heads, self.head_dim, self.dtype = layers, heads, head_dim, np.dtype(dtype)

    def append(self, layer, k_new, v_new):
        """Write the keys and values of the new tokens after the saved ones (block `layer`). The length grows when the last block writes."""
        n = k_new.shape[0]
        self.keys[layer, self.length:self.length + n] = k_new
        self.values[layer, self.length:self.length + n] = v_new

    def commit(self, n_new):
        """Say that n_new more tokens are now saved in every block."""
        self.length += n_new

    def get(self, layer, extra=0):
        """Keys and values of block `layer` for the saved tokens plus `extra` tokens just written (not yet committed)."""
        end = self.length + extra
        return self.keys[layer, :end], self.values[layer, :end]

    @property
    def nbytes_used(self):
        """Bytes taken by the saved tokens: the formula with this cache's own sizes."""
        return kv_cache_bytes(self.layers, self.heads, self.head_dim, self.length, bytes_per=self.dtype.itemsize)
