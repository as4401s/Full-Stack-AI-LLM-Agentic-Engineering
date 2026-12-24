"""catalog.py - the six models of the bake-off and the facts needed to compare them.

What it does
    Three open-weight models that run on your own computer through Ollama, and three closed models that are called over a paid
    API. Each entry carries the LiteLLM model name, the licence or terms, where it can be hosted and the list price per million
    tokens. Prices are the public list prices read on the date below; providers change them often, so check the pricing page
    before you rely on a number.

What it needs
    Nothing beyond Python.
"""
from dataclasses import dataclass

PRICES_CHECKED = "23 December 2026"


@dataclass(frozen=True)
class Model:
    key: str                 # short name used in tables and files
    label: str               # name shown in the report
    litellm_name: str        # "provider/model" as LiteLLM expects it
    open_weight: bool        # True: the weights can be downloaded; False: API only
    run_here: bool           # True: this lab runs it; False: the call is shown, not run
    licence: str             # licence of the weights, or the terms of a paid API
    hosting: str             # where it can run
    in_price: float          # US dollars per million input tokens (0 for a model on your own computer)
    out_price: float         # US dollars per million output tokens


MODELS = [
    Model("granite", "IBM Granite 4.0 350M", "ollama_chat/granite4:350m", True, True, "Apache 2.0",
          "your own computer or server", 0.0, 0.0),
    Model("qwen", "Qwen3 0.6B", "ollama_chat/qwen3:0.6b", True, True, "Apache 2.0",
          "your own computer or server", 0.0, 0.0),
    Model("gemma", "Gemma 4 E2B", "ollama_chat/gemma4:e2b", True, True, "Apache 2.0",
          "your own computer or server", 0.0, 0.0),
    Model("haiku", "Claude Haiku 5.5", "anthropic/claude-haiku-5-5", False, False, "Anthropic commercial terms",
          "Anthropic API, Amazon Bedrock, Google Cloud, Microsoft Foundry", 0.10, 0.50),
    Model("luna", "GPT-6 Luna", "openai/gpt-6-luna", False, False, "OpenAI services agreement",
          "OpenAI API, Microsoft Azure", 0.10, 0.50),
    Model("flashlite", "Gemini 3.5 Flash-Lite", "gemini/gemini-3.5-flash-lite", False, False, "Google API terms",
          "Gemini API, Google Cloud", 0.30, 2.50),
]

BY_KEY = {m.key: m for m in MODELS}
LOCAL_KEYS = [m.key for m in MODELS if m.run_here]
