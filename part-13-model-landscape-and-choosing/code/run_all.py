"""run_all.py - run the price maths, the bake-off, the cascade and the worked examples in order.

What it needs: Ollama with granite4:350m, qwen3:0.6b and gemma4:e2b, and the packages in pyproject.toml.
Run it: python run_all.py
"""
import cascade_demo
import model_bakeoff
import price_math
import worked_examples
from bakeoff.paths import run_and_save

if __name__ == "__main__":
    for name, module in (("price_math", price_math), ("model_bakeoff", model_bakeoff), ("cascade_demo", cascade_demo),
                         ("worked_examples", worked_examples)):
        run_and_save(name, module.main)
        print(flush=True)
