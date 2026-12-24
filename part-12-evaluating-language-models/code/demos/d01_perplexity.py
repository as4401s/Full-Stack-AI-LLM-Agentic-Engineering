"""Demo 1 - perplexity on held-out text, why bits per byte is the fair comparison, and a contamination check.

What it does: every model reads the same held-out web pages and clinic notes (the last 10 % of the lesson 9 data, which our model
never trained on) and predicts each next token. Perplexity is per token, and every model cuts text into its own tokens, so the
table also shows bits per byte, which divides the same total surprise by the bytes of the text. Our model appears twice: the base
model, and the assistant after chat fine-tuning. The last lines count held-out sentences that also sit in the training text.
What it needs: the three models (code/eval_lab/models.py). About a minute on a laptop processor once the models are downloaded.
What to expect: clinic notes look far easier for our base model than web pages, and the contamination count says why.
Run it: python -m demos.d01_perplexity
"""
from eval_lab.data import held_out_texts, repeated_share
from eval_lab.metrics import bits_per_byte, perplexity
from eval_lab.models import LABELS, get_model
from eval_lab.paths import run_and_save, save_results

ROWS = [("ours_base", "our small GPT, base"), ("ours", "our small GPT, assistant"), ("qwen", LABELS["qwen"]), ("smollm", LABELS["smollm"])]


def main():
    texts = held_out_texts()
    sizes = {name: sum(len(d.encode("utf-8")) for d in docs) for name, docs in texts.items()}
    print("held-out text: " + ", ".join(f"{name} {len(docs)} documents, {sizes[name]:,} bytes" for name, docs in texts.items()))
    print(f"\n{'model':26} {'text':9} {'tokens':>7} {'perplexity':>11} {'bits/byte':>10}")
    out = {}
    for key, label in ROWS:
        model = get_model("ours" if key == "ours_base" else key)
        total_nll, total_tokens = 0.0, 0
        for name, docs in texts.items():
            nll, n = model.text_nll(docs, base=True) if key == "ours_base" else model.text_nll(docs)
            total_nll, total_tokens = total_nll + nll, total_tokens + n
            out.setdefault(key, {})[name] = {"tokens": n, "perplexity": perplexity(nll, n), "bits_per_byte": bits_per_byte(nll, sizes[name])}
            print(f"{label:26} {name:9} {n:7,} {perplexity(nll, n):11.2f} {bits_per_byte(nll, sizes[name]):10.3f}")
        out[key]["all"] = {"tokens": total_tokens, "perplexity": perplexity(total_nll, total_tokens),
                           "bits_per_byte": bits_per_byte(total_nll, sum(sizes.values())), "params": model.params}
        print(f"{label:26} {'both':9} {total_tokens:7,} {out[key]['all']['perplexity']:11.2f} {out[key]['all']['bits_per_byte']:10.3f}")
    print("\nPerplexity is per token and token sizes differ, so compare the models on bits per byte (lower is better).")
    print("\ncontamination check: held-out sentences that also appear word for word in our training text")
    repeated = repeated_share()
    for name, (found, total) in repeated.items():
        print(f"   {name:9} {found} of {total}")
    out["repeated"] = repeated
    save_results("d01_perplexity", out)


if __name__ == "__main__":
    run_and_save("d01_perplexity", main)
