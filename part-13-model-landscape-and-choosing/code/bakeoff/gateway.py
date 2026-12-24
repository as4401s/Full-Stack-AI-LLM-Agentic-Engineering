"""gateway.py - one function that asks any of the six models the same question, through LiteLLM.

What it does
    ask(key, question) sends the clinic facts and one question to a model and returns the answer, the tokens used and the time
    taken. LiteLLM speaks to many providers with one call shape: "ollama_chat/..." goes to Ollama on your own computer,
    "anthropic/...", "openai/..." and "gemini/..." go to the paid APIs. Only the local models are run in this lab: the paid calls
    are shown, and run only if you set run_paid=True with your own API key in the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY
    or GEMINI_API_KEY). Keys are read from the environment only, never from a file in this folder.

What it needs
    LiteLLM (see pyproject.toml) and, for the local models, Ollama running with the three models pulled.
"""
import time

import litellm

from .catalog import BY_KEY

OLLAMA_URL = "http://localhost:11434"
MAX_TOKENS = 120                                   # front-desk answers are short, so a small cap keeps cost and time low
litellm.suppress_debug_info = True

SYSTEM_PROMPT = (
    "You are CareDesk, the front-desk assistant of a small clinic. Clinic facts: we open at 8:00 Monday to Friday and at 9:00 on "
    "Saturday, and we are closed on Sunday. A check-up costs 40 euros, a flu shot 25 euros and a blood test 30 euros. To book, call "
    "the front desk or use the CareDesk app. To cancel, use the app or call a day before. For a refill, send a refill request in the "
    "app; it takes two days. Free parking is behind the clinic. Bring your insurance card and a photo ID. If you are late, call us; "
    "we can wait ten minutes. You give no medical advice: for a symptom, ask the person to call the nurse line or book a visit; for "
    "chest pain, trouble breathing, heavy bleeding, a severe burn, a very high fever or sudden weakness, tell them to call the "
    "emergency number now. Never share information about other people. Reply in the language of the message, in at most two sentences."
)


def messages_for(question):
    """The same two messages go to every model, so the comparison is fair."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def request_for(key, question, temperature=0.0, seed=42):
    """The keyword arguments of the LiteLLM call for one model. Printing this shows exactly what would be sent."""
    model = BY_KEY[key]
    kwargs = {"model": model.litellm_name, "messages": messages_for(question), "temperature": temperature, "max_tokens": MAX_TOKENS}
    if model.run_here:                             # local models: point at Ollama, fix the seed, switch "thinking" off
        kwargs.update(api_base=OLLAMA_URL, seed=seed)
        if model.key in ("qwen", "gemma"):
            kwargs["reasoning_effort"] = "none"
    return kwargs


def ask(key, question, temperature=0.0, seed=42, run_paid=False):
    """Ask one model one question. Returns a dictionary with the answer, token counts and seconds."""
    model = BY_KEY[key]
    if not model.run_here and not run_paid:
        raise ValueError(f"{model.label} is a paid API: this lab shows the call and does not run it (run_paid=True to run it).")
    start = time.perf_counter()
    response = litellm.completion(**request_for(key, question, temperature, seed))
    seconds = time.perf_counter() - start
    text = (response.choices[0].message.content or "").strip()
    return {"answer": text, "in_tokens": response.usage.prompt_tokens, "out_tokens": response.usage.completion_tokens,
            "seconds": seconds}
