# Video 7 - The Transformer block and modern architectures

Video: [VIDEO LINK, to be added when the video is published]

**Learning goal:** see the one building block that a modern language model repeats again and again, and count what is inside it. The block keeps a shared notebook (the residual stream), rescales the numbers with RMSNorm, thinks alone with a SwiGLU network, and listens with grouped-query attention. Stack the block and you have a GPT; swap its feed-forward part for several specialists and you have a mixture of experts. The lesson ends with a counting recipe that turns any config file into the number of learned numbers in the model.

This lesson assumes basic coding skills and a little familiarity with machine learning. Every idea is introduced before it is used, with a small example you can repeat on a calculator. The same tiny vectors run through the video, `worked_examples.py` and the tests.

## What the lesson covers

The video has seven parts:

1. **One block, repeated.** A model with more than seven billion learned numbers is one block copied 32 times. The block as a recipe, the shared notebook (the residual stream) where every step adds a note and keeps the old line, and the same notebook in a real run.
2. **Keeping the numbers steady.** Why numbers are rescaled, LayerNorm and RMSNorm by hand on `[1, 2, 3, 4]`, which one recent models choose, and where the rescaling sits in the block (before each step, the "pre-norm" way). A think slide asks for the RMSNorm of `[3, 4]`.
3. **Private thinking time.** After the meeting every token thinks alone: widen, think, narrow. The dimmer switch (SiLU), SwiGLU by hand with the tiny tables, and why three tables of width 8d/3 cost the same as two tables of width 4d.
4. **Rounds of discussion.** Stacking blocks, the two ends of the stack, and three famous designs: GPT (decoder-only), BERT (encoder-only) and T5 (encoder and decoder), with the cells each reading rule fills. Why decoder-only won the chat race.
5. **Cheaper attention.** What the model keeps while it writes (the saved keys and values), sharing them between heads (multi-query and grouped-query attention), the memory saved at Mistral-7B sizes, a sliding window, and an overview of compressing the notes (latent attention). A think slide asks how much memory eight shared key-value heads save.
6. **A team of specialists.** A mixture of experts: the router by hand (scores, top choices, shares that add up to one), total versus active numbers for Mixtral-8x7B, and a short overview of pictures and sound as tokens and of mixed designs (attention plus state-space layers).
7. **Counting, the code and the lab.** Counting one block, a small GPT and a real seven billion model from their config files, a tour of `block.py`, `gpt.py` and `count_params.py`, a tiny GPT that learns one sentence, the tests, and a lab question: count the numbers of a new config before running the counter.

The next lessons return to these ideas: lesson 8 adds the K V cache, lesson 14 returns to multimodal models, lesson 20 returns to state-space designs, and lesson 38 returns to memory costs when many users share one server.

## Folder map

| Path | What it holds |
|---|---|
| `code/block_lab/numpy_blocks.py` | The small pieces of a block with plain NumPy: RMSNorm, LayerNorm, SwiGLU, the router, the saved-memory formula and the reading-rule cell counts |
| `code/block_lab/norms.py` | LayerNorm and RMSNorm as small PyTorch modules |
| `code/block_lab/swiglu.py` | The SwiGLU feed-forward network: three tables and a dimmer switch |
| `code/block_lab/attention.py` | Causal self-attention with shared keys and values (multi-head, grouped-query or multi-query) |
| `code/block_lab/block.py` | One pre-norm decoder block: two notes added to the shared notebook |
| `code/block_lab/moe.py` | A mixture of experts: a router and several specialist feed-forward networks |
| `code/block_lab/gpt.py` | A small GPT: token table, positions, a stack of blocks, a final normalization and an output table |
| `code/block_lab/config.py` | The size settings of one small GPT, with the names a Hugging Face `config.json` uses |
| `code/block_lab/count_params.py` | Counts the learned numbers of a decoder-only model from its `config.json` |
| `code/block_lab/report.py` | Small helpers that save every demo's printed output and numbers next to the code |
| `code/demos/` | Nine short demos, `d01` to `d09`, one per idea in the video |
| `code/tests/` | 17 pytest tests (9 need only NumPy, 8 need PyTorch) |
| `code/worked_examples.py` | Reproduces every small number calculated by hand in the video (NumPy only, no download) |
| `code/run_all.py` | Runs all nine demos in order and saves their output |
| `code/pyproject.toml`, `code/uv.lock` | The project recipe and the exact versions used in the recorded run |
| `data/configs/` | Four size files: GPT-2 small, Mistral-7B v0.1, Mixtral-8x7B v0.1 and the lab config |
| `data/expected_output/` | The real printed output of every command below, from the recorded run |
| `data/results/` | The numbers behind the demos as JSON |

## Run plan

| Mode | What | Cost |
|---|---|---|
| Any laptop or desktop with Python 3.12+ | every demo and test in this folder (the CPU is enough) | free |
| Needs the internet | demo 6 downloads one small file, the live Mistral-7B `config.json` (571 bytes), and compares it with the saved copy; it carries on with the saved copy when offline | free |
| Runs offline | demos 1, 2, 3, 4, 5, 7, 8 and 9, the tests and `worked_examples.py` need no download (the tests of the PyTorch code need PyTorch and skip themselves when it is missing) | free |
| Shown, not run | latent attention, pictures and sound as tokens, and mixed designs appear in the video as overview slides with no code | - |

The recorded run used uv 0.9.7, CPython 3.13.9, NumPy 2.5.5, PyTorch 2.15.0, huggingface_hub 2.5.0 and pytest 9.2.0 (see `data/expected_output/environment.txt`).

## Setup

Install [uv](https://docs.astral.sh/uv/), then from the `code/` folder:

```bash
cd code
uv sync                 # creates .venv and installs the exact versions from uv.lock
```

## Run it

```bash
uv run python worked_examples.py                # the hand calculations from the video (NumPy only, starts here)
uv run python -m demos.d01_norms                # our LayerNorm and RMSNorm against PyTorch's own, on [1, 2, 3, 4]
uv run python -m demos.d02_swiglu               # the dimmer switch with the tiny tables, and the three-table count
uv run python -m demos.d03_block_notebook       # one block writes two notes into the notebook; a stack keeps adding
uv run python -m demos.d04_gqa_check            # grouped-query attention against ordinary attention, and the memory it saves
uv run python -m demos.d05_moe_router           # which experts each token picks, the shares, total versus active
uv run python -m demos.d06_count_params_real    # count the learned numbers of real open models from their config files
uv run python -m demos.d07_tiny_gpt             # a small GPT: count, peek test, a moment of training, and a sentence it writes
uv run python -m demos.d08_reading_rules        # which cells GPT, BERT, T5 and a sliding window fill (NumPy only)
uv run python -m demos.d09_lab_question         # the lab question: count a new config
uv run pytest -v                                # 17 tests
uv run python run_all.py                        # all nine demos in one go; saves outputs to data/
```

The demos finish within seconds on a laptop CPU. Demo 6 asks the internet for one tiny file; with no connection it uses the saved copy in `data/configs/`.

## What you should see

The files in `data/expected_output/` hold the complete output. Highlights from the recorded run:

```text
$ uv run python -m demos.d01_norms
input                     [1.0, 2.0, 3.0, 4.0]
our LayerNorm             [-1.3416, -0.4472, 0.4472, 1.3416]
torch.nn.LayerNorm        [-1.3416, -0.4472, 0.4472, 1.3416]
our RMSNorm               [0.3651, 0.7303, 1.0954, 1.4606]
torch.nn.RMSNorm          [0.3651, 0.7303, 1.0954, 1.4606]
largest difference, LayerNorm: 0.00e+00   RMSNorm: 0.00e+00
RMSNorm of 10 x input     [0.3651, 0.7303, 1.0954, 1.4606] (the same output: the size of the input is removed)
mean square of the RMSNorm output: 1.0000
```

```text
$ uv run python -m demos.d02_swiglu
token vector x               [1.0, 2.0]
gate after SiLU (dimmers)    [0.7311, 1.7616, -0.2384]
up signal                    [3.0, 1.0, 5.0]
gate times up                [2.1932, 1.7616, -1.192]
new note (after down table)  [1.0011, 0.5696]
SwiGLU, d = 768, width 2,048 (3 tables): 4,718,592 numbers
older network, width 3,072 (2 tables) : 4,718,592 numbers
```

```text
$ uv run python -m demos.d03_block_notebook
notebook shape in and out: (1, 6, 32) -> (1, 6, 32)
new notebook = old notebook + attention note + feed-forward note, identical: True
typical size (RMS) of the notebook: start 0.965
  after block 1: 1.000
  after block 2: 1.022
  after block 3: 1.074
  after block 4: 1.092
  after block 5: 1.118
  after block 6: 1.187
  after block 7: 1.237
  after block 8: 1.313
```

```text
$ uv run python -m demos.d04_gqa_check
4 query heads, 2 key-value heads: each shared head serves 2 query heads
same output as ordinary multi-head attention with copied tables: True
largest weight above the diagonal: 0.0; largest row-sum error: 1.2e-07
memory of the saved keys and values at Mistral-7B sizes (32 blocks, head size 128, bf16):
  multi-head, 32 kv heads       524,288 bytes per token, 16.00 GiB for 32,768 tokens
  grouped-query, 8 kv heads     131,072 bytes per token,  4.00 GiB for 32,768 tokens
  multi-query, 1 kv head         16,384 bytes per token,  0.50 GiB for 32,768 tokens
```

```text
$ uv run python -m demos.d05_moe_router
4 experts, each token uses its best 2
  token 0: expert 0 (0.6740), expert 1 (0.3260)   shares add up to 1
  token 1: expert 3 (0.5246), expert 1 (0.4754)   shares add up to 1
  token 2: expert 2 (0.6152), expert 3 (0.3848)   shares add up to 1
  token 3: expert 0 (0.5746), expert 3 (0.4254)   shares add up to 1
  token 4: expert 0 (0.6436), expert 2 (0.3564)   shares add up to 1
  token 5: expert 0 (0.7154), expert 3 (0.2846)   shares add up to 1
token 0 by hand: share x answer of the first expert + share x answer of the second, manual blend identical: True
learned numbers: total 4,672 (router 64 + 4 experts x 1,152)
learned numbers used by one token: 2,368  (50.7 percent of the total)
```

```text
$ uv run python -m demos.d06_count_params_real
mistral_7b_v0.1  (llama, d_model 4,096, 32 blocks)
  one block: attention 41,943,040, feed-forward 176,160,768, normalization 8,192  -> 218,112,000
  token embedding              131,072,000    1.8 %
  blocks                     6,979,584,000   96.4 %
  final normalization                4,096    0.0 %
  output table                 131,072,000    1.8 %
  TOTAL                      7,241,732,096

mixtral_8x7b_v0.1  (mixtral, d_model 4,096, 32 blocks)
  one block: attention 41,943,040, feed-forward 1,409,318,912, normalization 8,192  -> 1,451,270,144
  token embedding              131,072,000    0.3 %
  blocks                    46,440,644,608   99.4 %
  final normalization                4,096    0.0 %
  output table                 131,072,000    0.3 %
  TOTAL                     46,702,792,704
  ACTIVE per token          12,879,925,248   27.6 % of the total

gpt2_small  (gpt2, d_model 768, 12 blocks)
  one block: attention 2,362,368, feed-forward 4,722,432, normalization 3,072  -> 7,087,872
  token embedding               38,597,376   31.0 %
  position embedding               786,432    0.6 %
  blocks                        85,054,464   68.3 %
  final normalization                1,536    0.0 %
  output table                           0    0.0 %
  TOTAL                        124,439,808

live config.json against the saved copy: 11 of 11 size fields identical
live total = 7,241,732,096
```

```text
$ uv run python -m demos.d07_tiny_gpt
vocabulary: 19 characters; d_model 48, 2 blocks, 4 query heads, 2 key-value heads
learned numbers, counted in the model: 54,288
learned numbers, from the formula + position table (32 x 48 = 1,536): 54,288   equal: True
peek test (change the last token: earlier outputs stay, the last one moves) passed: True
  step   0  loss 3.1371
  step 100  loss 0.0970
  step 200  loss 0.0550
  step 300  loss 0.0380
prompt 'the animal ' -> 'the animal stayed home because it was tired. '
```

```text
$ uv run python -m demos.d08_reading_rules
GPT (left to right), 4 tokens: 10 of 16 cells
    X . . .
    X X . .
    X X X .
    X X X X
BERT (both ways), 4 tokens: 16 of 16 cells
    X X X X
    X X X X
    X X X X
    X X X X
T5: encoder 4x4 = 16, decoder 3 tokens left to right = 6, cross-attention 3x4 = 12; total 34
  decoder
    X . .
    X X .
    X X X
  cross-attention (decoder rows read encoder columns)
    X X X X
    X X X X
    X X X X
sliding window of 3 on 8 tokens: 21 of 36 left-to-right cells
    X . . . . . . .
    X X . . . . . .
    X X X . . . . .
    . X X X . . . .
    . . X X X . . .
    . . . X X X . .
    . . . . X X X .
    . . . . . X X X
32,768 tokens: full left-to-right 536,887,296 cells; window of 4,096 125,831,168 cells
```

```text
$ uv run python -m demos.d09_lab_question
lab_config  (llama, d_model 1,024, 24 blocks)
  one block: attention 4,194,304, feed-forward 8,650,752, normalization 2,048  -> 12,847,104
  token embedding               32,768,000    8.8 %
  blocks                       308,330,496   82.5 %
  final normalization                1,024    0.0 %
  output table                  32,768,000    8.8 %
  TOTAL                        373,867,520
saved keys and values with 16 key-value heads: 98,304 bytes per token, 384 MiB for 4,096 tokens
with 4 key-value heads: 24,576 bytes per token, 96 MiB for 4,096 tokens (4 times smaller); total learned numbers 336,118,784
```

```text
$ uv run pytest -v
============================= test session starts ==============================
collecting ... collected 17 items

tests/test_numpy_blocks.py::test_rms_norm_of_one_two_three_four PASSED   [  5%]
tests/test_numpy_blocks.py::test_layer_norm_has_mean_zero_and_spread_one PASSED [ 11%]
tests/test_numpy_blocks.py::test_swiglu_hand_example PASSED              [ 17%]
tests/test_numpy_blocks.py::test_router_shares_add_up_to_one_and_top_one_is_certain PASSED [ 23%]
tests/test_numpy_blocks.py::test_kv_memory_ratios_at_mistral_sizes PASSED [ 29%]
tests/test_numpy_blocks.py::test_reading_rule_cell_counts PASSED         [ 35%]
tests/test_numpy_blocks.py::test_parameter_totals_of_the_real_configs PASSED [ 41%]
tests/test_numpy_blocks.py::test_twelve_d_squared_rule_for_gpt2_small_sizes PASSED [ 47%]
tests/test_numpy_blocks.py::test_worked_examples_print_the_numbers_of_the_video PASSED [ 52%]
tests/test_torch_blocks.py::test_norms_match_pytorch PASSED              [ 58%]
tests/test_torch_blocks.py::test_swiglu_keeps_the_shape_and_counts_three_tables PASSED [ 64%]
tests/test_torch_blocks.py::test_block_adds_two_notes_to_the_notebook PASSED [ 70%]
tests/test_torch_blocks.py::test_attention_is_causal_and_rows_add_up_to_one PASSED [ 76%]
tests/test_torch_blocks.py::test_grouped_query_equals_multi_head_with_copied_tables PASSED [ 82%]
tests/test_torch_blocks.py::test_moe_output_is_the_blend_of_the_chosen_experts PASSED [ 88%]
tests/test_torch_blocks.py::test_gpt_parameter_count_matches_the_formula PASSED [ 94%]
tests/test_torch_blocks.py::test_gpt_passes_the_peek_test PASSED         [100%]

============================== 17 passed in 0.41s ==============================
[exit 0]
```

Timings depend on your machine. The numbers repeat on the same versions, because the hand examples are fixed, the random inputs use fixed seeds and the counting is exact arithmetic. A newer release of a library can change the last digits of the printed vectors.

### What `worked_examples.py` reproduces

The video calculates small numbers by hand. `worked_examples.py` prints exactly those numbers using NumPy only and needs no download:

```text
$ uv run python worked_examples.py
== 1. The shared notebook (the residual stream)
  the notebook starts as the token vector: [1.0, 2.0, 3.0, 4.0]
  + note of block 1 attention: [0.5, -0.5, 0.0, 1.0]  -> notebook [1.5, 1.5, 3.0, 5.0]
  + note of block 1 feed-forward: [-1.0, 0.5, 0.5, 0.0]  -> notebook [0.5, 2.0, 3.5, 5.0]
  + note of block 2 attention: [0.25, 0.25, -0.5, 0.5]  -> notebook [0.75, 2.25, 3.0, 5.5]
  + note of block 2 feed-forward: [0.0, -0.25, 0.25, 0.5]  -> notebook [0.75, 2.0, 3.25, 6.0]
  new notebook = old notebook + note, so the first line of the notebook stays readable all the way
  the slope of x + f(x) is 1 + f'(x): even when f'(x) = 0 the signal passes with factor 1.0
  without the shared notebook, a factor 0.9 per layer over 32 layers leaves 0.9^32 = 0.0343 of the signal

== 2. LayerNorm versus RMSNorm on [1, 2, 3, 4]
  LayerNorm: mean = 2.5, centred = [-1.5, -0.5, 0.5, 1.5], variance = 1.25, standard deviation = 1.1180
             output = centred / 1.1180 = [-1.3416, -0.4472, 0.4472, 1.3416]
  RMSNorm:   mean of squares = (1 + 4 + 9 + 16) / 4 = 7.5, RMS = sqrt(7.5) = 2.7386
             output = x / 2.7386 = [0.3651, 0.7303, 1.0954, 1.4606]
  the mean square of the RMSNorm output is 1.0000: the typical size is 1
  ten times bigger input [10, 20, 30, 40] gives the same output: [0.3651, 0.7303, 1.0954, 1.4606]
  RMSNorm skips the subtraction of the mean: one step less, and in practice just as steady

== 3. The feed-forward network: SwiGLU as a dimmer switch
  SiLU(z) = z * sigmoid(z), a smooth dimmer:
       z    sigmoid(z)    SiLU(z)
    -4.0       0.0180    -0.0719
    -2.0       0.1192    -0.2384
     0.0       0.5000     0.0000
     1.0       0.7311     0.7311
     2.0       0.8808     1.7616
     4.0       0.9820     3.9281
  token vector x = [1.0, 2.0]; three hidden slots
  gate input  x.gate = [1.0, 2.0, -2.0]  -> SiLU = [0.7311, 1.7616, -0.2384]   (the third dimmer is almost closed)
  up signal   x.up   = [3.0, 1.0, 5.0]
  gate times up      = [2.1932, 1.7616, -1.192]
  down table gives the new note = [1.0011, 0.5696]
  tables of an older network with width 4d, d = 768: 2 x 768 x 3072 = 4,718,592
  SwiGLU with width 8d/3 = 2048: 3 x 768 x 2048 = 4,718,592  (both are 8 x d^2 = 4,718,592)

== 4. Rounds of discussion: GPT, BERT, T5 and the sliding window
  GPT (decoder-only, left to right), 4 tokens: 1 + 2 + 3 + 4 = 10 of 16 cells
  BERT (encoder-only, reads both ways), 4 tokens: every cell = 16 of 16
  T5 (encoder-decoder), 4 source tokens and 3 output tokens: encoder 16 + decoder 6 + cross-attention 12 = 34 cells
  sliding window of 3 on 8 tokens: 21 cells instead of 36 for the full left-to-right rule
  32,768 tokens with a window of 4,096 (the value in the Mistral-7B config): 125,831,168 cells instead of 536,887,296  (4.27 times fewer)

== 5. Multi-head, grouped-query and multi-query attention (Mistral-7B sizes)
  32 query heads, 8 key-value heads, 128 numbers per head, 32 blocks
  each key-value head is shared by 4 query heads: kv head 0 serves query heads [0, 1, 2, 3], kv head 7 serves [28, 29, 30, 31]
  memory for the saved keys and values of ONE token (2 for k and v x blocks x kv heads x head size x 2 bytes in bf16):
    multi-head (32 kv heads)      524,288 bytes per token =   512 KiB; 32,768 tokens = 16.00 GiB;     1x smaller than multi-head
    grouped-query (8 kv heads)    131,072 bytes per token =   128 KiB; 32,768 tokens =  4.00 GiB;     4x smaller than multi-head
    multi-query (1 kv head)        16,384 bytes per token =    16 KiB; 32,768 tokens =  0.50 GiB;    32x smaller than multi-head
  attention tables of one block: multi-head 67,108,864 vs grouped-query 41,943,040  (the k and v tables shrink 4 times)
  over 32 blocks the grouped-query version holds 805,306,368 fewer learned numbers
  think slide: 32 / 8 = 4, so 8 shared key-value heads need a quarter of the memory of 32

== 6. Mixture of experts: the router, total and active
  router scores for one token over 4 experts: [2.0, 0.5, 1.0, -1.0]
  top 2 experts: [0, 2] with scores [2.0, 1.0]
  softmax over the two scores: e^2 = 7.3891, e^1 = 2.7183, shares = [0.7311, 0.2689]  (add up to 1)
  expert 0 answers [1.0, 0.0], expert 2 answers [0.0, 2.0]; blend = 0.7311 x [1.0, 0.0] + 0.2689 x [0.0, 2.0] = [0.7311, 0.5379]
  Mixtral-8x7B: one expert = 3 x 4,096 x 14,336 = 176,160,768 numbers; 8 experts = 1,409,286,144 in each block
  total learned numbers  = 46,702,792,704  (about 46.7 billion)
  active for one token   = 12,879,925,248  (about 12.9 billion, only 2 of 8 experts per block)
  active share = 27.6 percent of the total

== 7. Pictures and sound as tokens (overview)
  a 224 x 224 picture cut into 16 x 16 patches: 14 x 14 = 196 patches = 196 tokens
  one patch holds 16 x 16 x 3 colours = 768 numbers; a table maps them to the width of the notebook
  30 seconds of sound at 100 frames per second: 3,000 frames; a convolution with stride 2 halves it: 1,500 tokens

== 8. Counting parameters
  attention: 4 tables of d x d = 4 x 768^2 = 2,359,296
  feed-forward: 8 x d^2 = 4,718,592
  one block: 12 x 768^2 = 12 x 589,824 = 7,077,888  (about 7.1 million)
  12 blocks: 12 x 7,077,888 = 84,934,656  (about 85 million) before the embeddings
  token embedding 50,257 x 768 = 38,597,376; positions 1,024 x 768 = 786,432
  estimate for the whole model: 124,318,464
  GPT-2 small counted exactly from its config (with biases and norms): 124,439,808  (the estimate is 0.10 percent short)
  Mistral-7B-v0.1 from its config.json: one block = attention 41,943,040 + feed-forward 176,160,768 + norms 8,192 = 218,112,000
    32 blocks = 6,979,584,000;  embedding 131,072,000;  output table 131,072,000;  final norm 4,096
    total = 7,241,732,096  (7.24 billion); the 32 blocks hold 96.4 percent of it
    one block = 13.00 x d^2 (12 x d^2 is the rule for plain multi-head attention and a 4d feed-forward network)

== 9. Pause and try it: the answers
  RMSNorm of [3, 4]: mean of squares = (9 + 16) / 2 = 12.5, RMS = sqrt(12.5) = 3.5355, output = [0.8485, 1.1314]
  8 shared key-value heads against 32: 32 / 8 = 4 times less memory for the saved keys and values
  d = 512, 6 blocks: 12 x 512^2 = 3,145,728 per block, 6 blocks = 18,874,368  (about 18.9 million)
  router scores [2, 0.5, 1, -1] with top 1 instead of top 2: expert 0 gets share 1 (softmax over a single score is 1)
  lab config (d 1,024, 24 blocks, 16 heads): one block = 4,194,304 + 8,650,752 + 2,048 = 12,847,104
    blocks 308,330,496; embedding 32,768,000; output table 32,768,000; total 373,867,520 (the blocks hold 82.5 percent)
[exit 0]
```

The same output is saved in `data/expected_output/worked_examples.txt`.

### Downloaded files (with checksums)

```text
model files used (source, file, bytes, sha256):
huggingface.co/mistralai/Mistral-7B-v0.1  config.json  571  cf25cdf4719f181d1d1d371973285d9afe9afde0d0c6a6fd48de857555ce1e0d
```

## Honest notes

- **The hand examples are tiny on purpose.** Vectors of two to four numbers let you check every step on a calculator. GPT-2 small uses 768 numbers per token and Mistral-7B uses 4,096; the steps are the same and only the sizes grow.
- **The counting rule is an estimate, and the counter is exact.** The rule of 12 times d squared per block (4 attention tables plus a feed-forward network of width 4d) gives 124,318,464 for GPT-2 small, which is 0.10 percent below the exact count of 124,439,808 from its config (biases and norms add the rest). One Mistral-7B block is 13 times d squared, because its feed-forward width is 14,336 and its keys and values are shared.
- **Mixtral counts come from the config file.** Total 46,702,792,704 learned numbers and 12,879,925,248 active for one token (27.6 percent) follow from the sizes in `data/configs/mixtral_8x7b_v0.1.json`: 8 experts per block, 2 chosen per token, grouped-query attention with 8 key-value heads. "Active" counts the attention, the router, the two chosen experts, the norms and the two end tables for one token.
- **The saved-memory numbers assume bf16 and Mistral-7B sizes.** 32 blocks, 128 numbers per head and 2 bytes per number give 524,288 bytes per token with 32 key-value heads, 131,072 with 8 and 16,384 with 1. Real serving systems add further overheads.
- **The router and the tiny GPT are for learning.** In demo 5 the router and the inputs are random, so the experts it picks carry no meaning. Demo 7 trains a 54,288-number GPT on one sentence for 300 steps; it memorises that sentence, which is enough to show the loss falling and the peek test passing; how a large model learns comes in later lessons.
- **The sliding window comes from the Mistral-7B config.** Its `sliding_window` value of 4,096 gives 125,831,168 of 536,887,296 cells at 32,768 tokens. Stacked blocks let information reach further than one window: 32 blocks with a window of 4,096 reach back 131,072 tokens in principle, and in practice the reach fades.
- **Latent attention, pictures and sound as tokens, and mixed designs are overview only.** The video names the ideas (compressing keys and values into a small latent vector, as in DeepSeek-V2; cutting a picture into patches; mixing attention with state-space layers) and says in which later lessons they return. No code here runs them.
- **Configs are public files.** Only the small `config.json` of Mistral-7B v0.1 is fetched when you run demo 6, and the model weights stay on the Hugging Face site. Check each model's licence before you reuse a model in your own project.
