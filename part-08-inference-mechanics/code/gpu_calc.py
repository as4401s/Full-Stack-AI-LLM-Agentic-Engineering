"""gpu_calc.py - a GPU-memory and speed calculator for serving a model (reused in Parts 8 and 9 of the course).

What it does
    From a model's sizes it works out: the KV-cache memory of one token and of one conversation, how many conversations fit in the
    memory left after the weights, and the fastest a single user can be served when every step must read the weights (decoding is
    limited by memory bandwidth).

What it needs
    Only the Python standard library.

What to expect
    Run:  python gpu_calc.py --preset llama3-8b
          python gpu_calc.py --layers 32 --kv-heads 8 --head-dim 128 --context 8192 --weights-gb 16 --free-gb 40 --bandwidth-tbs 1
    Memory is shown in GiB for the cache (1 GiB = 2^30 bytes) and in GB for the card (1 GB = 10^9 bytes), as in the lesson.
"""
import argparse

GIB = 2 ** 30
PRESETS = {      # layers, key-value heads, head size, bytes of weights in bf16 (2 bytes for each learned number), learned numbers
    "llama3-8b": dict(layers=32, kv_heads=8, head_dim=128, params=8_000_000_000),
    "mistral-7b": dict(layers=32, kv_heads=8, head_dim=128, params=7_241_732_096),
    "gpt2-small": dict(layers=12, kv_heads=12, head_dim=64, params=124_439_808),
}


def kv_cache_bytes(layers, kv_heads, head_dim, seq_len, batch=1, bytes_per=2):
    """KV-cache memory in bytes: 2 x blocks x key-value heads x head size x tokens x conversations x bytes per number."""
    return 2 * layers * kv_heads * head_dim * seq_len * batch * bytes_per


def conversations_that_fit(free_bytes, bytes_per_conversation):
    """How many whole conversations fit in the free memory."""
    return int(free_bytes // bytes_per_conversation)


def decode_tokens_per_second(weight_bytes, kv_bytes_read, bandwidth_bytes_per_s):
    """Single-user speed limit: each new token reads all the weights and the saved keys and values once."""
    return bandwidth_bytes_per_s / (weight_bytes + kv_bytes_read)


def main(argv=None):
    ap = argparse.ArgumentParser(description="KV-cache memory and decoding speed limit")
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--layers", type=int)
    ap.add_argument("--kv-heads", type=int)
    ap.add_argument("--head-dim", type=int)
    ap.add_argument("--context", type=int, default=8192, help="tokens in one conversation")
    ap.add_argument("--weights-gb", type=float, help="weights in GB (default: 2 bytes for each learned number of the preset)")
    ap.add_argument("--free-gb", type=float, default=40.0, help="GPU memory left after the weights, in GB")
    ap.add_argument("--bandwidth-tbs", type=float, default=1.0, help="memory bandwidth in TB per second")
    ap.add_argument("--bytes", type=int, default=2, help="bytes per number in the cache (2 = bf16)")
    a = ap.parse_args(argv)
    p = PRESETS.get(a.preset, {})
    layers = a.layers or p.get("layers"); kv_heads = a.kv_heads or p.get("kv_heads"); head_dim = a.head_dim or p.get("head_dim")
    if None in (layers, kv_heads, head_dim):
        ap.error("give --preset or all of --layers, --kv-heads and --head-dim")
    weights_gb = a.weights_gb if a.weights_gb is not None else (2 * p["params"] / 1e9 if p else 16.0)
    per_token = kv_cache_bytes(layers, kv_heads, head_dim, 1, bytes_per=a.bytes)
    per_conv = kv_cache_bytes(layers, kv_heads, head_dim, a.context, bytes_per=a.bytes)
    fit = conversations_that_fit(a.free_gb * 1e9, per_conv)
    speed_w = decode_tokens_per_second(weights_gb * 1e9, 0, a.bandwidth_tbs * 1e12)
    speed = decode_tokens_per_second(weights_gb * 1e9, per_conv, a.bandwidth_tbs * 1e12)
    print(f"KV cache for one token:        {per_token:,} bytes ({per_token / 1024:.0f} KiB)")
    print(f"KV cache for {a.context:,} tokens:     {per_conv / GIB:.3f} GiB")
    print(f"free memory {a.free_gb:g} GB holds:    {fit} conversations of {a.context:,} tokens")
    print(f"weights {weights_gb:g} GB at {a.bandwidth_tbs:g} TB/s: at most {speed_w:.1f} tokens per second for one user")
    print(f"plus reading the saved notes of one conversation: at most {speed:.1f} tokens per second")


if __name__ == "__main__":
    main()
