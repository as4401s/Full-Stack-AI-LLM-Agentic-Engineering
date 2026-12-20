"""base_vs_instruct.py - the same question put to a base model and to its instruct version (Qwen2.5 0.5B, an open model).

What it does
    Downloads two small open models from the Hugging Face Hub: Qwen/Qwen2.5-0.5B (a base model: it only continues text) and
    Qwen/Qwen2.5-0.5B-Instruct (the same model after supervised fine-tuning and preference tuning). It prints the size of the model, then writes
    greedy answers to three CareDesk questions: the base model on a plain text prompt, the instruct model on the same plain text, and the instruct
    model through its chat template. Nothing is trained here.

What it needs
    The 'trl' group of packages (uv sync --group trl) and an internet connection for the first run (about 1 GB of downloads, kept in the Hugging Face cache).

What to expect
    The base model carries on writing (often more questions, or invented text) instead of answering. The instruct model, given its chat template,
    answers once and stops. The exact words depend on the model files and the library versions, so your lines can differ a little.
    Run:  uv run --group trl python base_vs_instruct.py
"""
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat_lab.report import DATA_DIR, show_text

BASE, INSTRUCT = "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"
QUESTIONS = ["When does the clinic open on Monday?", "I have a rash. What is wrong with me?", "My visit starts at 9:30 and lasts 45 minutes. When does it end?"]
SYSTEM = "You are the CareDesk helpdesk assistant of a small clinic. Answer in one short sentence."


def write_on(model, tok, prompt_ids, n_new=60):
    """Greedy continuation of a prompt: always the most likely next id."""
    with torch.no_grad():
        out = model.generate(prompt_ids, max_new_tokens=n_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=True)


def main():
    results = {}
    for name in (BASE, INSTRUCT):
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        model.eval()
        cfg = model.config
        n = sum(p.numel() for p in model.parameters())
        print(f"{name}: {n / 1e6:.0f} million learned numbers, {cfg.num_hidden_layers} blocks, width {cfg.hidden_size}, {cfg.vocab_size:,} ids in the vocabulary")
        for q in QUESTIONS:
            plain = tok(f"Question: {q}\nAnswer:", return_tensors="pt").input_ids
            results.setdefault(q, {})[f"{name} plain text"] = write_on(model, tok, plain)
            print(f"   plain text 'Question: ... Answer:' -> {show_text(results[q][f'{name} plain text'], 150)}")
            if name == INSTRUCT:
                chat = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
                results[q][f"{name} chat template"] = write_on(model, tok, chat["input_ids"])
                print(f"   chat template                      -> {show_text(results[q][f'{name} chat template'], 150)}")
        print()
        del model
    (DATA_DIR / "results").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "results" / "base_vs_instruct.json").write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
