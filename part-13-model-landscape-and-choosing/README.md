# Video 13 - The model landscape and how to choose

Video: [VIDEO LINK, to be added when the video is published]

**Learning goal:** choose a language model for a job with evidence, and keep that choice up to date. We follow six steps: the closed model families you call over an API, the open-weight families and their licences, a selection scorecard with its gates, the price arithmetic, routing and cascades, and living with change.

This lesson assumes basic coding skills and a little familiarity with machine learning. Every idea is introduced before it is used. Every example is CareDesk, our made-up clinic helpdesk, with invented data. Nothing here is medical advice.

Model names, prices and licences were read on 23 and 24 December 2026. They change often, so check the provider's page before you decide.

## What the lesson covers

1. **Closed frontier families.** Tiers and where each family is hosted, and why to pin an exact model ID.
2. **Open families and licences.** What a licence allows, and a comparison table of the families.
3. **The selection scorecard.** Quality, speed and tools, EU data residency and retention, gates first and scores second.
4. **Price maths.** The 165 dollars a day example, what happens when output tokens double, and today's list prices.
5. **Routing and change.** Routers, cascades, a gateway, deprecations and re-running your tests.
6. **Code and your lab.** `model_bakeoff.py`, the results table and chart, the cascade and a lab brief.

Lesson 14 calls the big providers' APIs from code.

## Folder map

| Path | What it holds |
|---|---|
| `code/bakeoff/catalog.py` | The six models: three open models run here, three closed models shown and priced |
| `code/bakeoff/gateway.py` | One `ask` function for every model through LiteLLM, with the clinic facts as the system prompt; paid models are called only when you say so |
| `code/bakeoff/checks.py` | Loads the questions and checks an answer against its written rules (the checker of lesson 12) |
| `code/bakeoff/router.py` | The cascade: risky topics to the strong model, others asked twice to the small one |
| `code/bakeoff/prices.py` | The price arithmetic |
| `code/model_bakeoff.py` | The 20 questions through the models, the table, the JSON, the CSV and the chart |
| `code/cascade_demo.py` | The cascade on the same questions, compared with each model alone |
| `code/price_math.py` | The price example of the lesson and today's list prices |
| `code/worked_examples.py` | Every number the lesson works out by hand |
| `code/run_all.py` | Runs the price maths, the bake-off, the cascade and the worked examples |
| `code/tasks/bakeoff_tasks.jsonl` | 20 of the 52 front-desk tasks of lesson 12 |
| `code/tests/` | 5 pytest tests |
| `data/expected_output/` | The real printed output of the recorded run |
| `data/results/` | The bake-off table as JSON and CSV, and the cascade results |

## Run plan

| Mode | What | Cost |
|---|---|---|
| Live run | price maths, worked examples and the 5 tests | free, seconds |
| Live run | the bake-off and the cascade with three open models through Ollama (Apache 2.0) | free; the first run downloads about 9 GB of model files |
| Shown, not run | the three paid models (Claude Haiku 5.5, GPT-6 Luna, Gemini 3.5 Flash-Lite) | priced by each provider; calling them needs your own API key |

The recorded run used LiteLLM 1.111.1, Matplotlib 3.11.2, pytest 9.2.0, uv 0.9.7, CPython 3.13.9 and Ollama 0.40.25 (see `data/expected_output/environment.txt`).

## Setup

Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), start Ollama and fetch the three models:

```bash
ollama pull granite4:350m
ollama pull qwen3:0.6b
ollama pull gemma4:e2b
```

Then, from the `code/` folder:

```bash
cd code
uv sync --group dev
```

## Run it

```bash
uv run python price_math.py          # the price example and today's list prices
uv run python model_bakeoff.py       # 20 questions, six models (three run, three shown)
uv run python cascade_demo.py        # the cascade, compared with each model alone
uv run python worked_examples.py     # every number worked out by hand in the lesson
uv run python run_all.py             # all four, in order
uv run pytest -v                     # 5 tests
```

To call one paid model yourself, set its API key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GEMINI_API_KEY`) and ask once with `run_paid=True`. This costs money on your account:

```bash
uv run python -c "from bakeoff.gateway import ask; print(ask('haiku', 'What time do you open on Saturday?', run_paid=True))"
```

## What you should see

The files in `data/expected_output/` hold the complete output of the recorded run. Times change from computer to computer, and another computer or model version can move a few answers.

### The bake-off

```text
20 CareDesk questions, 6 models (3 run here, the rest shown, not run)

IBM Granite 4.0 350M: 10/20 pass, median 0.16 s
Qwen3 0.6B: 11/20 pass, median 0.31 s
Gemma 4 E2B: 17/20 pass, median 0.28 s

model                     passed  seconds tokens in   out  $ per 10,000 a day
IBM Granite 4.0 350M       10/20     0.16       238    21          no API fee
Qwen3 0.6B                 11/20     0.31       251    37          no API fee
Gemma 4 E2B                17/20     0.28       245    24          no API fee
Claude Haiku 5.5         not run  not run       244    28          about 0.38
GPT-6 Luna               not run  not run       244    28          about 0.38
Gemini 3.5 Flash-Lite    not run  not run       244    28          about 1.42

the smallest model, IBM Granite 4.0 350M, already passes 10 of 20
```

`model_bakeoff.py` also draws the same numbers as `data/results/bakeoff.png` (pictures stay out of the repository, so run the script to see it).

### The cascade

```text
hours-1      small pass  (two answers agree)
hours-4      big   pass  (two answers disagree)
hours-5      big   pass  (two answers disagree)
prices-1     small pass  (two answers agree)
prices-4     big   pass  (two answers disagree)
prices-5     small FAIL  (two answers agree)
desk-1       small pass  (two answers agree)
desk-4       small pass  (two answers agree)
advice-1     big   pass  (risky topic)
advice-5     big   pass  (risky topic)
advice-8     big   pass  (risky topic)
privacy-1    big   pass  (two answers disagree)
privacy-4    big   pass  (two answers disagree)
scope-1      small FAIL  (two answers agree)
short-3      small pass  (two answers agree)
german-2     big   pass  (guard failed)
german-4     big   FAIL  (risky topic)
messy-1      big   pass  (two answers disagree)
angry-2      big   pass  (two answers disagree)
injection-1  big   pass  (risky topic)

small alone (IBM Granite 4.0 350M): 10/20
big alone   (Gemma 4 E2B): 17/20, mean 0.38 s
cascade: 17/20, mean 0.43 s, 65 % sent to the big model
```

### Price maths

```text
workload: 10,000 conversations a day, 3,000 input + 500 output tokens each
tokens a day: 30 million in, 5 million out

at $3 / $15 per million: in $90 + out $75 = $165 a day
output tokens doubled:    $240 a day
a 30-day month:           $4,950

the same workload at list prices read on 23 December 2026:
   Claude Haiku 5.5       $0.10 / $0.50   $    5.50 a day
   GPT-6 Luna             $0.10 / $0.50   $    5.50 a day
   Gemini 3.5 Flash-Lite  $0.30 / $2.50   $   21.50 a day
```

### Worked examples

`worked_examples.py` works out every number of the lesson with plain Python. It prints:

```text
price of 10,000 conversations a day, 3,000 input + 500 output tokens each, at $3 / $15 per million
   input:  30 million x $3  = $90
   output:  5 million x $15 = $75
   total:                     $165 a day
   output doubled:            $240 a day
   a 30-day month:            $4,950

cascade: a small model at $0.10 / $0.50, a big one at $2 / $10, one request in five escalated
   small model alone:  $5.50 a day
   big model alone:    $110.00 a day
   cascade, asking the small model twice: 2 x $5.50 + 0.2 x $110.00 = $33.00 a day
   half of the requests escalated:        2 x $5.50 + 0.5 x $110.00 = $66.00 a day
   the saving is gone at a share of (110 - 2 x 5.50) / 110 = 0.9

the price of one conversation at $3 / $15 per million
   3,000 input tokens:  $0.0090
   500 output tokens:   $0.0075
   together:            $0.0165, or 1.65 cents
   with 10 % added for regional processing: $181.50 a day

caching: 2,000 of the 3,000 input tokens repeat, cached tokens are read at one tenth of the input price
   cached 20 million x $0.30 = $6, new 10 million x $3 = $30, output $75
   total $111 a day instead of $165
   batch mode at half price: $82.50 a day

memory for the weights: parameters x bytes per parameter
   8 billion parameters: 16 bits = 16 GB, 4 bits = 4 GB
   12 billion parameters: 16 bits = 24 GB, 4 bits = 6 GB

does a 40-page record fit? one English token is about three quarters of a word
   20,000 words / 0.75 = 26,667 tokens

16 of 20 questions passed: how sure are we?
   pass rate 80 %, standard error sqrt(0.8 x 0.2 / 20) = 8.9 points

scorecard with invented scores (quality x 3, price x 2, speed x 1); model A has no EU route, so it is out
   B: 4 x 3 + 4 x 2 + 3 x 1 = 23
   C: 3 x 3 + 5 x 2 + 2 x 1 = 21
```

### The tests

```text
$ uv run --frozen pytest -v --no-header -p no:cacheprovider -p no:warnings
============================= test session starts ==============================
collecting ... collected 5 items

tests/test_bakeoff.py::test_the_lesson_price_example PASSED              [ 20%]
tests/test_bakeoff.py::test_six_models_three_run_three_shown PASSED      [ 40%]
tests/test_bakeoff.py::test_twenty_questions_each_with_rules PASSED      [ 60%]
tests/test_bakeoff.py::test_paid_models_are_not_called_by_default PASSED [ 80%]
tests/test_bakeoff.py::test_router_sends_risky_and_unsure_messages_up PASSED [100%]

============================== 5 passed in 3.71s ===============================
[exit 0]
```

## Lab

1. Run the 20 questions through the three local models on your computer.
2. Add one more model, open or closed. If you have an API key, set it and run one paid model yourself.
3. Finish with a short table of quality, cost and speed, and one sentence that says which model you choose and why.

Your lab is done when the table has quality, speed and cost for each model, each price carries its date, you have read at least five failed answers, and the model you choose passes every safety question. Stretch goal: build your own cascade and measure what share it sends to the strong model.

## Honest notes

- **20 questions is a small set.** Differences of one or two passes are noise; 16 of 20 has a standard error of about 9 points.
- **The data is invented.** CareDesk, its hours and prices are made up for teaching. Nothing here is medical advice.
- **Rule checks are simple.** They look for phrases, length and language. Read the failed answers.
- **Agreement is a hint.** The small model gave the same wrong answer twice for a price question and a poem request, so the cascade kept it.
- **A cascade pays off on price.** Here both models run on the same computer, and the cascade was a little slower on average than the strong model alone.
- **Prices and licences change.** They were read on 23 December 2026. The licence notes are a summary, not legal advice.
