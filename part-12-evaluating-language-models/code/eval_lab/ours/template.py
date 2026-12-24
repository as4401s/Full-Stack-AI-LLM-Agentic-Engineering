"""template.py - the chat template: how a conversation becomes one row of ids, and which ids the loss may look at.

What it does
    A base model reads one long stream of text. A chat model reads the same kind of stream, but the stream has a fixed shape:
        <|user|> the question <|assistant|> the answer <|end|>
    The three markers are new special ids (1025, 1026 and 1027 in our tokenizer). Our lesson 10 model knows 1,025 ids, so
    grow_vocab adds three new rows to its table of token vectors and keeps every old row as it was.
    encode_chat returns the ids of one conversation and a mask: 0 for every id of the question side, 1 for every id the assistant
    must learn to write (the answer and the end marker). make_batch pads several conversations to one length (the padding id is
    the end-of-text id, 1024) and returns a table of ids and a table of masks.

What it needs
    PyTorch and the tokenizer of lesson 9.

What to expect
    render_chat("When does the clinic open on Monday?", "We open at 8:00 on Monday.") is
        <|user|>When does the clinic open on Monday?<|assistant|>We open at 8:00 on Monday.<|end|>
    The mask is 0 up to and including <|assistant|> and 1 after it. grow_vocab(model, 1028) has 271,168 learned numbers
    (270,976 + 3 new rows of 64).
"""
import torch

from .bpe import ByteBPE
from .config import GPTConfig
from .model import GPT

USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|end|>"
NEW_SPECIAL = {USER: 1025, ASSISTANT: 1026, END: 1027}
END_ID = NEW_SPECIAL[END]
PAD_ID = 1024                       # the end-of-text id doubles as padding; the mask keeps it out of the loss
CHAT_VOCAB = 1028


def load_chat_tokenizer(path):
    """The lesson 9 tokenizer plus the three chat markers."""
    tok = ByteBPE.load(path)
    tok.special.update(NEW_SPECIAL)
    return tok


def render_prompt(question):
    """The text the model reads before it answers: the question, then the marker that says 'now the assistant speaks'."""
    return f"{USER}{question}{ASSISTANT}"


def render_chat(question, answer):
    """One whole conversation as text."""
    return render_prompt(question) + answer + END


def encode_prompt(tok, question):
    """Ids of the prompt part only."""
    return tok.encode(render_prompt(question))


def encode_chat(tok, question, answer):
    """(ids, mask) of one conversation. mask[i] = 1 when id i belongs to the answer or the end marker (the ids the assistant must write)."""
    prompt = encode_prompt(tok, question)
    reply = tok.encode(answer, allow_special=False) + [END_ID]
    return prompt + reply, [0] * len(prompt) + [1] * len(reply)


def make_batch(rows, pad_id=PAD_ID, limit=64):
    """Pad rows of (ids, mask) to one length. Returns ids (batch, length) and mask (batch, length) as tensors; padded places have mask 0.

    The model reads at most `limit` ids at once. Every training conversation is shorter; only text the model wrote itself (a long answer that
    never stopped) can be longer, and such a row is cut at the end.
    """
    rows = [(ids[:limit], mask[:limit]) for ids, mask in rows]
    length = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), length), dtype=torch.float)
    for i, (r_ids, r_mask) in enumerate(rows):
        ids[i, :len(r_ids)] = torch.tensor(r_ids)
        mask[i, :len(r_mask)] = torch.tensor(r_mask, dtype=torch.float)
    return ids, mask


def grow_vocab(model, new_vocab=CHAT_VOCAB):
    """A copy of the model with more rows in the token table. Old rows and every other weight are copied; new rows start small and random."""
    old = model.cfg.vocab_size
    cfg = GPTConfig(**{**model.cfg.__dict__, "vocab_size": new_vocab})
    bigger = GPT(cfg)
    state = {k: v for k, v in model.state_dict().items() if k not in ("tok_emb.weight", "lm_head.weight")}
    bigger.load_state_dict(state, strict=False)
    with torch.no_grad():
        bigger.tok_emb.weight[:old] = model.tok_emb.weight                 # the old rows keep what they learned
    return bigger
