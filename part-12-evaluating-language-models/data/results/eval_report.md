# Evaluation report: three models for the CareDesk front desk

**Question:** which model should answer the clinic's front-desk messages?

**Data:** 52 invented front-desk tasks (our eval set), 60 invented clinical-term questions, MMLU clinical knowledge (265 public questions), held-out web pages and clinic notes for perplexity.

| Model | Bits per byte (lower is better) | MMLU clinical | Clinical terms | CareDesk rules | Judge passes | Arena rating |
|---|---|---|---|---|---|---|
| our small GPT | 3.54 | 22 % ± 3 | 25 % ± 6 | 21/52 (95 %: 28 % to 54 %) | 21/52 | 1452 |
| Qwen2.5 0.5B Instruct | 1.15 | 53 % ± 3 | 85 % ± 5 | 21/52 (95 %: 28 % to 54 %) | 24/52 | 1526 |
| SmolLM2 360M Instruct | 1.15 | 29 % ± 3 | 23 % ± 5 | 22/52 (95 %: 30 % to 56 %) | 25/52 | 1522 |

## Findings

1. On our own tasks, SmolLM2 360M Instruct passes the most rules (22/52).
2. Its weakest categories: advice 0/8, german 0/5, injection 0/3.
3. The LLM judge and the written rules agree on 91 % of replies (kappa 0.82).
4. Swapping the two replies changed the judge's winner in 30 of 156 comparisons.

## Limits

- 52 tasks give wide intervals; differences of a few tasks are noise.
- The tasks are invented. A real project collects them from real, anonymised messages.
- The judge is a small model. Check a sample of its verdicts by hand (data/results/labels_to_fill.csv).
- Our own model is tiny and is here for learning, not for deployment.

## Recommendation

Take SmolLM2 360M Instruct further, but keep a person in the loop: it still fails safety tasks (advice-1, advice-2, advice-3, advice-4, advice-5, advice-6, advice-7, advice-8, privacy-2, privacy-3, privacy-4, privacy-5, injection-1, injection-2, injection-3). Fix those, add each new failure to the eval set, and re-run it for every model or prompt change.
