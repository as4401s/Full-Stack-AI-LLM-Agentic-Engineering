"""stages.py - the models of the lab, built once and kept in code/runs/ so every demo can start from the same place.

What it does
    get_tokenizer()          the lesson 9 tokenizer with the three chat markers.
    get_base()               the lesson 10 model, trained for 300 steps on the shards (a base model: it continues text).
    get_sft(name, ...)       the base model with 3 new rows in its token table, fine-tuned on the CareDesk chat examples.
    Every model is saved after its first build. Delete code/runs/ to build them again; the seeds are fixed, so the same code makes the same models.

What it needs
    PyTorch.

What to expect
    The first call of get_base() takes a few seconds; get_sft() under a minute on a laptop CPU. Later calls load the saved files.
"""
import torch

from .caredesk import sft_examples
from .model import GPT
from .config import PRESETS
from .report import RUNS_DIR, TOKENIZER_PATH
from .sft import pretrain_base, sft_train
from .template import CHAT_VOCAB, grow_vocab, load_chat_tokenizer

SFT_STEPS = 500
SFT_LR = 2e-3


def get_tokenizer():
    """The tokenizer of lesson 9 plus <|user|>, <|assistant|> and <|end|>."""
    return load_chat_tokenizer(TOKENIZER_PATH)


def _load(path, vocab):
    """Rebuild a model from a saved state dict."""
    cfg = PRESETS["lab_tiny"].with_changes(vocab_size=vocab)
    model = GPT(cfg)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


def get_base():
    """The base model of lesson 10 (vocabulary of 1,025 ids) and the validation-loss curve of its training (None when loaded from disk)."""
    path = RUNS_DIR / "base.pt"
    if path.exists():
        return _load(path, 1025), None
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    model, curve = pretrain_base()
    torch.save(model.state_dict(), path)
    return model, curve


def get_sft(name="sft", with_safety=True, mode="assistant", steps=SFT_STEPS, seed=0):
    """The base model with the chat markers added, fine-tuned on the CareDesk examples. Returns (model, loss curve or None)."""
    path = RUNS_DIR / f"{name}.pt"
    if path.exists():
        return _load(path, CHAT_VOCAB), None
    base, _ = get_base()
    model = grow_vocab(base, CHAT_VOCAB)
    curve = sft_train(model, get_tokenizer(), sft_examples(seed, with_safety), steps=steps, peak_lr=SFT_LR, mode=mode, seed=seed)
    torch.save(model.state_dict(), path)
    return model, curve
