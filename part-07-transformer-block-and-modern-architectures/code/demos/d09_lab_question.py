"""d09_lab_question.py - the lab question: count a model before you run the counter.

What it does
    Counts the learned numbers of the lab model (data/configs/lab_config.json: d_model 1,024, 24 blocks, 16 heads, vocabulary 32,000)
    with count_params.py, then shows what happens to the memory of the saved keys and values when the 16 key-value heads become 4.

What it needs
    Only the standard library.

What to expect
    One block 12,847,104; total 373,867,520; the 24 blocks hold about 82.5 percent. With 4 key-value heads the cache shrinks 4 times.
"""
import json
from pathlib import Path

from block_lab.count_params import count_from_config, format_report, kv_cache_bytes
from block_lab.report import save_results

CONFIG_DIR = Path(__file__).resolve().parents[2] / "data" / "configs"


def main():
    cfg = json.loads((CONFIG_DIR / "lab_config.json").read_text(encoding="utf-8"))
    report = count_from_config(cfg)
    print(format_report("lab_config", report))
    per_token, total = kv_cache_bytes(report, 4096)
    print(f"saved keys and values with {cfg['num_key_value_heads']} key-value heads: {per_token:,} bytes per token, {total / 2 ** 20:.0f} MiB for 4,096 tokens")
    gqa = dict(cfg, num_key_value_heads=4)
    r2 = count_from_config(gqa)
    p2, t2 = kv_cache_bytes(r2, 4096)
    print(f"with 4 key-value heads: {p2:,} bytes per token, {t2 / 2 ** 20:.0f} MiB for 4,096 tokens ({per_token // p2} times smaller); total learned numbers {r2['total']:,}")
    save_results("d09_lab_question", dict(total=report["total"], per_layer=report["per_layer"], gqa_total=r2["total"], cache_mib=[total / 2 ** 20, t2 / 2 ** 20]))


if __name__ == "__main__":
    main()
