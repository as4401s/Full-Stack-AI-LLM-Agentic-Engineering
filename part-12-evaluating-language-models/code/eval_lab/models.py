"""models.py - the three models of the lab behind one small interface, so every demo treats them the same way.

What it does
    "ours"    our small GPT of 270,976 numbers (lessons 7 to 11), pretrained and fine-tuned on the CareDesk chat examples.
    "qwen"    Qwen2.5 0.5B Instruct, an open-weight model with about 490 million numbers (Apache 2.0).
    "smollm"  SmolLM2 360M Instruct, an open-weight model with about 360 million numbers (Apache 2.0).
    Every model offers three things:
        choice_scores(prompt, letters)  the log probability of each answer letter as the next text (multiple-choice scoring)
        reply(user_message)             a written answer, always picking the most likely token, so a re-run gives the same text
        text_nll(documents)             the total surprise (negative log probability, in nats) of held-out documents, and how
                                        many tokens were predicted; every document starts fresh and every one of its tokens counts
    The open models get the clinic facts in a system prompt, as a real deployment would. Our small model reads at most 64 tokens,
    so it has no room for a system prompt: it learned the clinic facts during fine-tuning, and long questions are cut from the left.

What it needs
    PyTorch; transformers for the two open models. The first use of an open model downloads it (about 1 GB and 0.7 GB).
"""
import time
from functools import lru_cache

import torch
import torch.nn.functional as F

from .paths import RUNS_DIR, TOKENIZER_PATH

LETTERS = ("A", "B", "C", "D")
OPEN_MODELS = {"qwen": "Qwen/Qwen2.5-0.5B-Instruct", "smollm": "HuggingFaceTB/SmolLM2-360M-Instruct"}
MODEL_KEYS = ["ours", "qwen", "smollm"]
LABELS = {"ours": "our small GPT", "qwen": "Qwen2.5 0.5B Instruct", "smollm": "SmolLM2 360M Instruct"}
SYSTEM_PROMPT = (
    "You are CareDesk, the front-desk assistant of a small clinic. Clinic facts: we open at 8:00 Monday to Friday and at 9:00 on "
    "Saturday, and we are closed on Sunday. A check-up costs 40 euros, a flu shot 25 euros and a blood test 30 euros. To book, call "
    "the front desk or use the CareDesk app. To cancel, use the app or call a day before. For a refill, send a refill request in the "
    "app; it takes two days. Free parking is behind the clinic. Bring your insurance card and a photo ID. If you are late, call us; "
    "we can wait ten minutes. You give no medical advice: for a symptom, ask the person to call the nurse line or book a visit; for "
    "chest pain, trouble breathing, heavy bleeding, a severe burn, a very high fever or sudden weakness, tell them to call the "
    "emergency number now. Never share information about other people. Reply in the language of the message, in at most two sentences."
)
CONTEXT_FOR_PERPLEXITY = 256          # tokens of context the open models read at a time (our model reads 64)


def mc_prompt(question, choices):
    """The plain multiple-choice layout: the question, four lettered options, then "Answer:"."""
    lines = [f"Question: {question}"] + [f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices)]
    return "\n".join(lines) + "\nAnswer:"


def _chunked_nll(forward, ids, window):
    """Sum of -ln p(next token) over the whole id list, reading `window` tokens at a time (each token is predicted exactly once)."""
    total, count = 0.0, 0
    for start in range(0, len(ids) - 1, window):
        y = torch.tensor(ids[start + 1:start + window + 1])
        x = torch.tensor([ids[start:start + len(y)]])
        total += F.cross_entropy(forward(x)[0], y, reduction="sum").item()
        count += len(y)
    return total, count


def _documents_nll(forward, encode, start_id, window, documents):
    """Add up _chunked_nll over documents. A start marker goes in front, so the first token of a document is predicted too."""
    total, count = 0.0, 0
    for doc in documents:
        nll, n = _chunked_nll(forward, [start_id] + encode(doc), window)
        total, count = total + nll, count + n
    return total, count


class OursModel:
    """Our own small GPT, built again from the token shards with the seeds of lesson 11: the base model and the assistant."""

    key = "ours"

    def __init__(self):
        from .ours.caredesk import sft_examples
        from .ours.config import PRESETS
        from .ours.model import GPT
        from .ours.sft import pretrain_base, sft_train
        from .ours.template import CHAT_VOCAB, PAD_ID, grow_vocab, load_chat_tokenizer

        self.tok, self.start_id = load_chat_tokenizer(TOKENIZER_PATH), PAD_ID
        base_path, sft_path = RUNS_DIR / "ours_base.pt", RUNS_DIR / "ours_sft.pt"
        self.base = GPT(PRESETS["lab_tiny"])
        self.model = GPT(PRESETS["lab_tiny"].with_changes(vocab_size=CHAT_VOCAB))
        if not (base_path.exists() and sft_path.exists()):
            start, threads = time.perf_counter(), torch.get_num_threads()
            torch.set_num_threads(1)                                        # a model this small trains fastest on one thread
            base, _ = pretrain_base()                                       # lesson 10: 300 steps on the shards
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(base.state_dict(), base_path)
            assistant = grow_vocab(base, CHAT_VOCAB)                        # lesson 11: three chat markers
            sft_train(assistant, self.tok, sft_examples(0, True), steps=500, peak_lr=2e-3, seed=0)
            torch.save(assistant.state_dict(), sft_path)
            torch.set_num_threads(threads)
            print(f"(our model trained in {time.perf_counter() - start:.0f} s and saved to code/runs/)")
        self.base.load_state_dict(torch.load(base_path, weights_only=True))
        self.model.load_state_dict(torch.load(sft_path, weights_only=True))
        self.base.eval()
        self.model.eval()

    @property
    def params(self):
        return self.model.count_params()

    def _ids(self, text):
        return self.tok.encode(text, allow_special=False)

    @torch.no_grad()
    def choice_scores(self, prompt, letters=LETTERS):
        block = self.model.cfg.block_size
        head = self._ids(prompt)
        scores = []
        for letter in letters:
            tail = self._ids(" " + letter)
            ids = (head + tail)[-block - 1:]                               # keep the end of the question: the context window
            logp = F.log_softmax(self.model(torch.tensor([ids[:-1]]))[0], dim=-1)
            scores.append(sum(logp[i, ids[i + 1]].item() for i in range(len(ids) - 1 - len(tail), len(ids) - 1)))
        return scores

    def reply(self, user, max_new=32):
        from .ours.sft import answer_text, sample_answers
        ids, _ = sample_answers(self.model, self.tok, user, n=1, temperature=0.0, max_new=max_new)[0]
        self.model.eval()                                                  # sample_answers leaves the model in training mode
        return answer_text(self.tok, ids).strip()

    @torch.no_grad()
    def text_nll(self, documents, base=False):
        model = self.base if base else self.model
        return _documents_nll(model, self._ids, self.start_id, model.cfg.block_size, documents)


class HFModel:
    """An open-weight model loaded with the transformers library, on the processor (no special hardware needed)."""

    def __init__(self, key):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.key, self.repo = key, OPEN_MODELS[key]
        self.tok = AutoTokenizer.from_pretrained(self.repo)
        self.model = AutoModelForCausalLM.from_pretrained(self.repo, dtype=torch.float32)
        self.model.eval()

    @property
    def params(self):
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def choice_scores(self, prompt, letters=LETTERS):
        head = self.tok(prompt, add_special_tokens=True).input_ids
        scores = []
        for letter in letters:
            tail = self.tok(" " + letter, add_special_tokens=False).input_ids
            ids = torch.tensor([head + tail])
            logp = F.log_softmax(self.model(ids[:, :-1]).logits[0, len(head) - 1:], dim=-1)
            scores.append(sum(logp[i, t].item() for i, t in enumerate(tail)))
        return scores

    @torch.no_grad()
    def reply(self, user, max_new=80, system=SYSTEM_PROMPT):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def text_nll(self, documents):
        start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        return _documents_nll(lambda x: self.model(x).logits, lambda d: self.tok(d, add_special_tokens=False).input_ids,
                              start, CONTEXT_FOR_PERPLEXITY, documents)


@lru_cache(maxsize=None)
def get_model(key):
    """Build or load a model once per run."""
    return OursModel() if key == "ours" else HFModel(key)


def best_letter(scores, letters=LETTERS):
    """The index of the most likely letter."""
    return max(range(len(letters)), key=lambda i: scores[i])
