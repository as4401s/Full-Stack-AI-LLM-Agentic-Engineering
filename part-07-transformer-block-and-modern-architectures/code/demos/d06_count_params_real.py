"""d06_count_params_real.py - count the learned numbers of real open models from their config.json files.

What it does
    Reads the saved config.json of Mistral-7B-v0.1, Mixtral-8x7B-v0.1 and GPT-2 small (data/configs), counts every weight table with
    block_lab/count_params.py and prints the tables. When the internet is available it also downloads the live Mistral-7B-v0.1
    config.json and checks that every size field matches the saved copy.

What it needs
    Only the standard library for the counting; huggingface_hub for the optional live comparison (the demo carries on without it).

What to expect
    Mistral-7B-v0.1: 7,241,732,096 numbers, 96.4 percent of them in the 32 blocks. Mixtral-8x7B: 46,702,792,704 total and
    12,879,925,248 active. GPT-2 small: 124,439,808.
"""
import json
from pathlib import Path

from block_lab.count_params import count_from_config, format_report
from block_lab.report import save_results

CONFIG_DIR = Path(__file__).resolve().parents[2] / "data" / "configs"
SIZE_FIELDS = ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "vocab_size",
               "max_position_embeddings", "rms_norm_eps", "sliding_window", "tie_word_embeddings", "model_type"]


def live_check():
    """Download the live Mistral-7B-v0.1 config.json and compare the size fields with the saved copy."""
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("mistralai/Mistral-7B-v0.1", "config.json")
    except Exception as err:                                 # offline, or the hub is busy: the saved copy is still used
        print(f"live comparison skipped ({type(err).__name__}): the saved copy in data/configs is used")
        return None
    live = json.loads(Path(path).read_text(encoding="utf-8"))
    saved = json.loads((CONFIG_DIR / "mistral_7b_v0.1.json").read_text(encoding="utf-8"))
    diffs = {k: (saved.get(k), live.get(k)) for k in SIZE_FIELDS if saved.get(k) != live.get(k)}
    print(f"live config.json against the saved copy: {len(SIZE_FIELDS) - len(diffs)} of {len(SIZE_FIELDS)} size fields identical" + (f"; different: {diffs}" if diffs else ""))
    print(f"live total = {count_from_config(live)['total']:,}")
    return dict(identical_fields=len(SIZE_FIELDS) - len(diffs), checked=len(SIZE_FIELDS), differences=diffs)


def main():
    results = {}
    for name in ("mistral_7b_v0.1", "mixtral_8x7b_v0.1", "gpt2_small"):
        cfg = json.loads((CONFIG_DIR / f"{name}.json").read_text(encoding="utf-8"))
        report = count_from_config(cfg)
        print(format_report(name, report))
        print()
        results[name] = dict(total=report["total"], active=report["active"], per_layer=report["per_layer"], parts=report["parts"])
    results["live_check"] = live_check()
    save_results("d06_count_params_real", results)


if __name__ == "__main__":
    main()
