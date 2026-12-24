"""data.py - the two text sources of the perplexity test and the public benchmark.

What it does
    held_out_texts()  the last 10 % of the web pages and clinic notes of lesson 9, which our model never trained on, turned back
                      into text and cut into documents. Every model reads exactly this text.
    repeated_share()  how many of the held-out sentences also appear word for word in the training text (contamination).
    mmlu_clinical()   the "clinical knowledge" subject of MMLU, a public benchmark (MIT licence) of 265 four-option questions,
                      downloaded from the Hugging Face hub on first use.

What it needs
    NumPy and the tokenizer of lesson 9; the datasets library for MMLU.
"""
import re

from .ours.data import load_streams, split_stream
from .ours.template import load_chat_tokenizer
from .paths import SHARD_DIR, TOKENIZER_PATH

END_OF_TEXT = "<|endoftext|>"


def _split_texts():
    """{source: (training text, held-out text)}."""
    tok = load_chat_tokenizer(TOKENIZER_PATH)
    return {name: tuple(tok.decode(part.tolist()) for part in split_stream(ids)) for name, ids in load_streams(SHARD_DIR).items()}


def held_out_texts():
    """{"web": [documents], "clinical": [documents]} of the held-out ids."""
    return {name: [d for d in held.split(END_OF_TEXT) if d.strip()] for name, (_, held) in _split_texts().items()}


def repeated_share(min_chars=20):
    """{source: (held-out sentences also found in the training text, held-out sentences)}."""
    out = {}
    for name, (train, held) in _split_texts().items():
        parts = re.split(r"(?<=[.!?])\s+|" + re.escape(END_OF_TEXT), held)
        sentences = [p.strip() for p in parts if len(p.strip()) > min_chars]
        out[name] = (sum(s in train for s in sentences), len(sentences))
    return out


def mmlu_clinical():
    """A list of {"question", "choices", "answer"} for MMLU clinical knowledge (test split)."""
    from datasets import load_dataset

    rows = load_dataset("cais/mmlu", "clinical_knowledge", split="test")
    return [{"question": r["question"], "choices": list(r["choices"]), "answer": int(r["answer"])} for r in rows]
