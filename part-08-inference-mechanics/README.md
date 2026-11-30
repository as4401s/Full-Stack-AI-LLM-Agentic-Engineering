# Video 8 - Inference mechanics

Video: [VIDEO LINK, to be added when the video is published]

**Learning goal:** watch a trained model answer a question and understand what each step costs. An answer has two stages: reading the prompt (prefill, all positions at once) and writing the reply (decode, one token at a time). The finished work is saved in the stenographer's notes, the K V cache. We calculate how much memory those notes need, find the speed limit that memory sets, see why serving many people at once is cheaper per token, and meet three ways to make answers faster or tidier: a drafter that guesses ahead, a grammar that keeps the output valid, and a thinking budget.

This lesson assumes basic coding skills and a little familiarity with machine learning. Every idea is introduced before it is used, with a small example you can repeat on a calculator. The same numbers run through the video, `worked_examples.py` and the tests.

## What the lesson covers

The video has seven parts:

1. **The two stages of an answer.** One question from the moment it arrives to the last word: prefill reads the whole prompt in one parallel step, decode writes one token at a time. Why the first word takes longer than the rest, and what the generation loop looks like in code.
2. **The stenographer's notes.** Without a cache every new token repeats the work on the whole text; with the cache each new token needs one new position. Counting the work by hand (prompt 100, new 50: 6,225 token passes against 149), counting in the real run, and timing both loops side by side. A think slide asks for the counts of a smaller example.
3. **How much memory the notes need.** One formula: 2 x blocks x key-value heads x head size x tokens x bytes. One token of an 8B-style model needs 131,072 bytes (128 KiB), one 8,192-token chat needs 1.000 GiB, longer chats grow in a straight line, and sharing keys and values (grouped-query attention) keeps the notes small. A think slide asks how many chats fit in 40 GB (37).
4. **Speed, and what limits it.** The three numbers users feel: time to first token (TTFT), time per output token (TPOT) and throughput. Decoding is limited by memory bandwidth: 16 GB of weights at 1 TB per second is 16 ms per token, about 62.5 tokens per second. A think slide asks for the same limit for a 7B model.
5. **Serving many people at once.** Batching reads the weights once for many chats (the bus and the taxis): cost per token falls to about a tenth with 32 chats while each user waits longer. The throughput-against-wait curve, and a real matrix timed with 1 to 64 vectors. A short note on what real servers such as vLLM add.
6. **Faster and tidier answers.** Speculative decoding by hand (1 + a + a^2 + a^3 gives tokens per check), a grammar mask by hand (blocked tokens get share 0, the rest are divided again), reasoning models, thinking tokens and thinking budgets. Think slide: tokens per check with a = 0.5 and 3 drafts.
7. **The code and the lab.** A tour of `kv_cache.py`, `generate.py` and `gpu_calc.py`, the nine demos, the tests, and a lab question: with 16,384-token chats, how many chats fit in 40 GB, and how fast is one user?

The next lessons return to these ideas: lesson 37 returns to the weights when we shrink them (quantization), lesson 38 returns to the batching bus and the paged K V cache (vLLM and other inference engines), and lesson 43 returns to serving on many machines (KServe, llm-d and distributed inference).

## Folder map

| Path | What it holds |
|---|---|
| `code/inference_lab/kv_cache.py` | The K V cache (the stenographer's notes) and the memory formula |
| `code/inference_lab/tiny_gpt.py` | A small decoder-only model in NumPy that generates with and without the cache and counts its token passes |
| `code/inference_lab/decoding.py` | Speculative decoding, grammar masks and thinking budgets |
| `code/inference_lab/report.py` | Small helpers that save every demo's printed output and numbers next to the code |
| `code/generate.py` | The generation loop with and without the cache, timed side by side |
| `code/gpu_calc.py` | The GPU-memory and speed calculator, reused in later parts of the course |
| `code/demos/` | Nine short demos, `d01` to `d09`, one per idea in the video |
| `code/tests/` | 21 pytest tests (NumPy and the standard library only) |
| `code/worked_examples.py` | Reproduces every small number calculated by hand in the video (standard library only, no download) |
| `code/run_all.py` | Runs all nine demos in order and saves their output |
| `code/pyproject.toml`, `code/uv.lock` | The project recipe and the exact versions used in the recorded run |
| `data/expected_output/` | The real printed output of every command below, from the recorded run |
| `data/results/` | The numbers behind the demos as JSON |

## Run plan

| Mode | What | Cost |
|---|---|---|
| Any laptop or desktop with Python 3.12+ | every demo, the calculator and the tests in this folder (the CPU is enough) | free |
| Runs offline | everything here needs no download after `uv sync` | free |
| Shown, not run | paged memory in vLLM, continuous batching and the details of production reasoning models appear in the video as overview slides with no code | - |

The recorded run used the versions listed in `data/expected_output/environment.txt` (uv 0.9.7, CPython 3.13.9, NumPy 2.5.5 and pytest 9.2.0).

## Setup

Install [uv](https://docs.astral.sh/uv/), then from the `code/` folder:

```bash
cd code
uv sync                 # creates .venv and installs the exact versions from uv.lock
```

## Run it

```bash
uv run python worked_examples.py                    # the hand calculations from the video (standard library only, starts here)
uv run python -m demos.d01_prefill_decode           # prefill against decode on the tiny GPT
uv run python -m demos.d02_operation_counts         # token passes with and without the cache
uv run python -m demos.d03_kv_memory                # the memory formula, checked against a real cache
uv run python -m demos.d04_timing                   # both loops timed side by side
uv run python -m demos.d05_bandwidth_speed          # the speed limit, TTFT, TPOT and throughput
uv run python -m demos.d06_batching                 # batching: the model and a real matrix timing
uv run python -m demos.d07_speculative              # speculative decoding
uv run python -m demos.d08_constrained              # a grammar mask
uv run python -m demos.d09_thinking_budget          # thinking budgets and the lab question
uv run python generate.py                           # the generation loop with and without the cache
uv run python gpu_calc.py --preset llama3-8b        # the calculator (also: mistral-7b, gpt2-small, or your own sizes)
uv run pytest -v                                    # 21 tests
uv run python run_all.py                            # all nine demos in one go; saves outputs to data/
```

The demos finish within seconds on a laptop CPU. The calculator also accepts your own sizes, for example `uv run python gpu_calc.py --layers 32 --kv-heads 8 --head-dim 128 --context 16384 --weights-gb 16 --free-gb 40 --bandwidth-tbs 1`.

## What you should see

The files in `data/expected_output/` hold the complete output. This is the output of the recorded run:

```text
$ uv run python -m demos.d01_prefill_decode
prompt: 100 tokens, new tokens: 50
prefill: 1 step with 100 positions, 19.3 ms in total, 0.193 ms for each position
decode:  49 steps with 1 position each (49 positions), 0.487 ms for each step
time to the first new token (the pause): 19.3 ms
time between later tokens (the stream):  0.487 ms
a position costs 2.5 times more time in decode than in prefill
```

```text
$ uv run python -m demos.d02_operation_counts
prompt 100 tokens, 50 new tokens
without the cache (formula): 6,225 token passes
with the cache (formula):    149 token passes
counted by the model: 6,225 without the cache, 149 with the cache, same tokens: True
the cache saves 41.8 times the work

new tokens | without cache | with cache | times fewer
        10 |         1,045 |        109 |         9.6
        50 |         6,225 |        149 |        41.8
       100 |        14,950 |        199 |        75.1
       200 |        39,900 |        299 |       133.4
       500 |       174,750 |        599 |       291.7
```

```text
$ uv run python -m demos.d03_kv_memory
tiny GPT after 200 tokens: the cache holds 819,200 bytes; formula says 819,200; formula equals the real cache: True

8B-style model: 32 blocks, 8 key-value heads, head size 128, 2 bytes per number
  one token:                131,072 bytes = 128 KiB
  one 8,192-token chat:     1,073,741,824 bytes = 1.000 GiB
  context | cache for one conversation
    1,024 |    0.12 GiB
    8,192 |    1.00 GiB
   32,768 |    4.00 GiB
  131,072 |   16.00 GiB
  with 32 key-value heads (no sharing) one 8,192-token chat needs 4.000 GiB: 4 times more
free memory 40 GB / 1.0737 GB per chat = 37.25, so 37 whole conversations fit
```

```text
$ uv run python -m demos.d04_timing
prompt 64 tokens; best of 3 runs each
new tokens | passes (no cache) | passes (cache) | seconds (no cache) | seconds (cache) | faster by
        16 |             1,144 |             79 |              0.073 |           0.009 |     8.2 x
        32 |             2,544 |             95 |              0.171 |           0.015 |    11.7 x
        64 |             6,112 |            127 |              0.459 |           0.027 |    17.3 x
       128 |            16,320 |            191 |              1.516 |           0.053 |    28.7 x
       256 |            49,024 |            319 |              6.448 |           0.106 |    60.6 x
same tokens both ways: True
```

```text
$ uv run python -m demos.d05_bandwidth_speed
teaching GPU: 1 TB/s memory bandwidth, 100 TFLOPS; model: 8B numbers = 16 GB
decode limit, weights only: 16 GB / 1 TB/s = 16.0 ms per token = 62.5 tokens per second
plus the saved notes of one 8,192-token chat (1.000 GiB): 17.1 ms per token = 58.6 tokens per second

memory bandwidth (TB/s) | tokens per second for one user (weights only)
                    0.5 |     31.2
                      1 |     62.5
                      2 |    125.0
                   3.35 |    209.4
                      8 |    500.0

prefill of a 1,000-token prompt: 2 x 8e+09 x 1,000 = 1.6e+13 operations / 1e+14 per second = 0.16 s
TTFT (time to first token):        0.16 s
TPOT (time per output token):      16.0 ms
a 200-token answer takes:        0.16 + 199 x 16.0 ms = 3.34 s
throughput of this one user:       200 / 3.34 = 59.8 tokens per second
```

```text
$ uv run python -m demos.d06_batching
teaching GPU: 1 TB/s; weights 16 GB; notes of one 8,192-token chat 1.000 GiB; free memory 40 GB
conversations | step time | tokens per second (GPU) | wait between tokens (user) | cost per token (1 user = 1.00)
            1 |   17.1 ms |                    58.6 |                    17.1 ms |     1.00
            2 |   18.1 ms |                   110.2 |                    18.1 ms |     0.53
            4 |   20.3 ms |                   197.1 |                    20.3 ms |     0.30
            8 |   24.6 ms |                   325.3 |                    24.6 ms |     0.18
           16 |   33.2 ms |                   482.2 |                    33.2 ms |     0.12
           32 |   50.4 ms |                   635.4 |                    50.4 ms |     0.09
           37 |   55.7 ms |                   663.9 |                    55.7 ms |     0.09

measured on this computer (one 4096 x 4096 matrix):
vectors in the batch | milliseconds for the whole batch | milliseconds for each vector
                   1 |                            0.448 |                       0.4482
                   2 |                            2.728 |                       1.3641
                   4 |                            2.738 |                       0.6846
                   8 |                            1.388 |                       0.1734
                  16 |                            1.398 |                       0.0874
                  32 |                            1.422 |                       0.0444
                  64 |                            1.587 |                       0.0248
```

```text
$ uv run python -m demos.d07_speculative
large model alone: 120 large passes (1 prefill + 119 one-token steps)
speculative: drafter writes 4 tokens, the large model checks them in one pass
same text: True
speculative: 38 large passes (1 prefill + 37 checks); drafter passes: 164
drafts checked 107, accepted 86: acceptance rate 0.804
tokens per check: measured 3.22; formula with a = 0.80: 3.39

acceptance rate a | tokens per large pass with k = 4 drafts: (1 - a^(k+1)) / (1 - a)
              0.5 | 1.9375
              0.6 | 2.3056
              0.7 | 2.7731
              0.8 | 3.3616
              0.9 | 4.0951
```

```text
$ uv run python -m demos.d08_constrained
by hand: scores [3.0, 1.0, 0.0, 2.0, -1.0] rule allows tokens [1, 2, 4]
  shares over the allowed tokens: [0.0, 0.6652, 0.2447, 0.0, 0.09] (sum 1.0 )

rule: '{"id": ' then 1 to 3 digits then '}'
constrained output: {"id": 706}
allowed tokens at each step: [1, 1, 1, 1, 1, 1, 1, 10, 11, 11, 1]
over 20 prompts: constrained text has the shape 20 of 20 times; free text of the same length 0 of 20
```

```text
$ uv run python -m demos.d09_thinking_budget
decode speed 58.6 tokens per second = 17.1 ms for each token
thinking tokens | seconds of thinking | extra notes in memory
              0 |                 0.0 |              0.00 GiB
            500 |                 8.5 |              0.06 GiB
          2,000 |                34.1 |              0.24 GiB
          8,000 |               136.6 |              0.98 GiB
         32,000 |               546.4 |              3.91 GiB

lab question: how many chats fit in 40 GB of free memory?
  8,192 tokens                    1.000 GiB each -> 37 chats
  8,192 + 4,000 thinking tokens   1.488 GiB each -> 25 chats
  16,384 tokens                   2.000 GiB each -> 18 chats
```

```text
$ uv run python generate.py
tiny GPT: 853,120 learned numbers, 4 blocks, prompt 64 tokens, 128 new tokens
same tokens: True
without the cache: 16,320 token passes, 1.522 s (11.89 ms for each new token)
with the cache:    191 token passes, 0.052 s (0.40 ms for each new token)
token passes: 85.4 times fewer with the cache; time: 29.4 times faster
```

```text
$ uv run python gpu_calc.py --preset llama3-8b
KV cache for one token:        131,072 bytes (128 KiB)
KV cache for 8,192 tokens:     1.000 GiB
free memory 40 GB holds:    37 conversations of 8,192 tokens
weights 16 GB at 1 TB/s: at most 62.5 tokens per second for one user
plus reading the saved notes of one conversation: at most 58.6 tokens per second
```

```text
$ uv run pytest -v
...
============================== 21 passed in 1.83s ==============================
```

Timings depend on your computer. The counts (token passes, bytes, GiB, chats) repeat exactly, because they are arithmetic on fixed sizes. The milliseconds and the "faster by" ratios change from run to run: the demo table above shows 28.7 times at 128 new tokens, while `generate.py` shows 29.4 times in another run with the same loops, and the demo and `generate.py` count the same 16,320 and 191 token passes.

### What `worked_examples.py` reproduces

The video calculates small numbers by hand. `worked_examples.py` prints exactly those numbers using only the standard library and needs no download:

```text
1. THE GENERATION LOOP: how many token positions go through the model
   tiny example: prompt 4 tokens, 3 new tokens
   without a cache every step repeats the whole text: 4 + 5 + 6 = 15 passes
   with a cache: prefill 4 + 2 one-token steps = 6 passes
   lesson example: prompt 100, new 50
   without: 100 + 101 + ... + 149 = 50 x 100 + (0 + 1 + ... + 49) = 5,000 + 1,225 = 6,225
   with:    100 + 49 = 149
   the cache does 41.8 times less work

2. KV-CACHE MEMORY: 2 x blocks x key-value heads x head size x tokens x bytes
   one token: 2 x 32 x 8 x 128 x 2 = 131,072 bytes = 128 KiB
   one 8,192-token chat: 131,072 x 8,192 = 1,073,741,824 bytes = 1.000 GiB
   free memory 40 GB = 40,000,000,000 bytes; 40,000,000,000 / 1,073,741,824 = 37.25 -> 37 whole chats
   with 32 key-value heads instead of 8 the cache is 4 times bigger: 4.0 GiB per chat

3. DECODING SPEED: every new token reads all the weights once
   16 GB / 1 TB per second = 16 ms per token -> 1 / 0.016 = 62.5 tokens per second (about 60)
   add the saved notes of one 8,192-token chat: (16 GB + 1.074 GB) / 1 TB per second = 17.1 ms -> 58.6 tokens per second
   prefill of 1,000 tokens: 2 x 8 billion x 1,000 = 1.6e13 operations / 1e14 per second = 0.16 s  (TTFT)
   TPOT = 16 ms; a 200-token answer takes 0.16 + 199 x 0.016 = 3.34 s -> 59.8 tokens per second for this user

4. BATCHING: step time = (weights + conversations x notes) / bandwidth
    1 conversation: (16 GB + 1 x 1.074 GB) / 1 TB per second = 17.1 ms per step -> 58.6 tokens per second for the GPU
   32 conversations: (16 GB + 32 x 1.074 GB) / 1 TB per second = 50.4 ms per step -> 635.4 tokens per second for the GPU
   cost per token with 32 conversations: 0.09 of the cost with 1 (about 10.8 times cheaper); each user waits 50.4 ms instead of 17.1 ms

5. SPECULATIVE DECODING: tokens from one large pass with acceptance a = 0.8 and k = 4 drafts
   1 + a + a^2 + a^3 + a^4 = 1.0000 + 0.8000 + 0.6400 + 0.5120 + 0.4096 = 3.3616
   closed form (1 - a^5) / (1 - a) = (1 - 0.32768) / 0.2 = 3.3616
   so 100 tokens need about 29.7 large passes instead of 100

6. GRAMMAR MASK: shares over the allowed tokens only
   scores [3.0, 1.0, 0.0, 2.0, -1.0] - the rule allows tokens [1, 2, 4]
   e^score of the allowed tokens: 2.7183, 1.0000, 0.3679; sum 4.0862
   shares: token 1: 0.6652, token 2: 0.2447, token 4: 0.0900; every other token: 0
   token 0 had the highest score (3) but the rule switches it off

7. THINKING BUDGET: every thinking token is one decode step
   2,000 thinking tokens x 17.1 ms = 34.1 s; extra notes 0.24 GiB
   8,000 thinking tokens x 17.1 ms = 136.6 s; extra notes 0.98 GiB

```

## Honest notes

- **The tiny GPT is a teacher, not a chatbot.** It has random weights (853,120 learned numbers, 4 blocks). It exists to count work and to time the two loops; the text it writes carries no meaning. The same loop runs inside every real model.
- **The timing ratio depends on the computer.** Without the cache the work per new token grows with the text so far; with the cache it stays flat. The size of the gap in seconds (28.7 times in the demo, 29.4 times in `generate.py`) belongs to this computer and this tiny model; the token passes (16,320 against 191) are exact.
- **The big-model numbers are a model, not a measurement.** The sizes follow an 8B-style model (32 blocks, 8 key-value heads, head size 128, bf16: 2 bytes per number, 16 GB of weights). The teaching card (1 TB per second of memory bandwidth, 100 TFLOPS) is a round-number card, not a particular product. Real servers measure their own numbers; the formulas give the limit they approach.
- **GiB and GB are different units.** The cache is counted in GiB (1 GiB is 2^30 = 1,073,741,824 bytes) and the card in GB (10^9 bytes), as in the video. That is why 40 GB divided by 1.000 GiB is 37.25 and 37 whole chats fit.
- **The batching table is the video's model.** Step time = (weights + chats x notes of one chat) / bandwidth. The real-matrix table in demo 6 shows the same effect (one vector 0.448 ms, 64 vectors 1.587 ms) and some irregularity: the maths library may switch its method between one, two and four vectors, so the row for 2 vectors is slower than the model predicts.
- **Speculative decoding keeps the text.** The demo checks that the large model alone and the speculative loop write the same text (greedy rule). The measured 3.22 tokens per check sits a little under the formula's 3.39 because the formula assumes an independent acceptance rate a = 0.80 for every draft.
- **The grammar demo is small on purpose.** It uses a rule of the shape `{"id": N}` with one to three digits. The mask keeps the allowed tokens and divides again by the new total; the same idea works for JSON schemas and other grammars in real engines.
- **Reasoning models are overview plus arithmetic.** Thinking tokens are ordinary decode steps, so each one costs one step of time and 128 KiB of notes at 8B-style sizes. The demo adds up that cost; training such models comes in later lessons.
- **vLLM, quantization and distributed serving are named, not run.** The video says which later lessons return to them.
