"""d05_bandwidth_speed.py - why decoding is limited by memory bandwidth, and the three numbers users feel: TTFT, TPOT, throughput.

What it does
    Uses round numbers for a teaching GPU (1 TB per second of memory bandwidth, 100 TFLOPS of arithmetic) and an 8B-style model (16 GB
    of weights in 2 bytes per number):
      - decode speed limit for one user: each new token reads all the weights once, so tokens per second = bandwidth / weight bytes;
      - the same with the saved notes of one 8,192-token chat added to every read;
      - prefill time of a 1,000-token prompt (limited by arithmetic: 2 x numbers x tokens operations);
      - time to first token (TTFT), time per output token (TPOT) and throughput of one 200-token answer.

What it needs
    Only the Python standard library (the calculator gpu_calc.py sits next to this folder's code).

What to expect
    62.5 tokens per second from the weights alone (about 60), 58.6 with the saved notes; TTFT about 0.16 s; TPOT about 17 ms.
"""
from gpu_calc import GIB, decode_tokens_per_second, kv_cache_bytes
from inference_lab.report import save_results

BANDWIDTH = 1e12          # bytes per second (1 TB/s), a round number for teaching
FLOPS = 100e12            # operations per second (100 TFLOPS), a round number for teaching
PARAMS = 8e9              # learned numbers of the 8B-style model
WEIGHT_BYTES = 2 * PARAMS # 2 bytes per number -> 16 GB


def main():
    print(f"teaching GPU: {BANDWIDTH / 1e12:g} TB/s memory bandwidth, {FLOPS / 1e12:g} TFLOPS; model: {PARAMS / 1e9:g}B numbers = {WEIGHT_BYTES / 1e9:g} GB")
    speed = decode_tokens_per_second(WEIGHT_BYTES, 0, BANDWIDTH)
    print(f"decode limit, weights only: {WEIGHT_BYTES / 1e9:g} GB / {BANDWIDTH / 1e12:g} TB/s = {1000 / speed:.1f} ms per token = {speed:.1f} tokens per second")
    chat = kv_cache_bytes(32, 8, 128, 8192)
    speed_chat = decode_tokens_per_second(WEIGHT_BYTES, chat, BANDWIDTH)
    print(f"plus the saved notes of one 8,192-token chat ({chat / GIB:.3f} GiB): {1000 / speed_chat:.1f} ms per token = {speed_chat:.1f} tokens per second")
    print()
    print("memory bandwidth (TB/s) | tokens per second for one user (weights only)")
    table = {}
    for tbs in (0.5, 1, 2, 3.35, 8):
        table[tbs] = decode_tokens_per_second(WEIGHT_BYTES, 0, tbs * 1e12)
        print(f"{tbs:>23g} | {table[tbs]:>8.1f}")
    print()
    prompt_tokens, answer_tokens = 1000, 200
    prefill_ops = 2 * PARAMS * prompt_tokens
    ttft = prefill_ops / FLOPS
    tpot = 1 / speed
    total = ttft + (answer_tokens - 1) * tpot
    print(f"prefill of a {prompt_tokens:,}-token prompt: 2 x {PARAMS:.0e} x {prompt_tokens:,} = {prefill_ops:.1e} operations / {FLOPS:.0e} per second = {ttft:.2f} s")
    print(f"TTFT (time to first token):        {ttft:.2f} s")
    print(f"TPOT (time per output token):      {1000 * tpot:.1f} ms")
    print(f"a {answer_tokens}-token answer takes:        {ttft:.2f} + {answer_tokens - 1} x {1000 * tpot:.1f} ms = {total:.2f} s")
    print(f"throughput of this one user:       {answer_tokens} / {total:.2f} = {answer_tokens / total:.1f} tokens per second")
    save_results("d05_bandwidth_speed", dict(speed_weights_only=speed, speed_with_chat=speed_chat, table=table, ttft_s=ttft, tpot_ms=1000 * tpot,
                                             answer_s=total, throughput=answer_tokens / total))


if __name__ == "__main__":
    main()
