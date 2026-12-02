# Video 10 - Write and pretrain a GPT

Video: [VIDEO LINK, to be added when the video is published]

**Learning goal:** see how a small GPT is put together and trained, from an empty model to a trained one, and learn to tell from the training curves whether a run is healthy. We build the model from the pieces of lessons 4 to 9, follow the recipe that trains it, watch its curves for signs of health and of trouble, save and resume a run, work out how much computing a run needs, and see how many GPUs share one run. The lab trains a real model with PyTorch on a laptop CPU, on the token files from lesson 9.

This lesson assumes basic coding skills and a little familiarity with machine learning. Every idea is introduced before it is used, with a small example you can repeat on a calculator. The same numbers run through the video, `worked_examples.py` and the tests. The whole lab runs in about six minutes on a laptop CPU.

## What the lesson covers

The video has seven parts:

1. **What a model says as it learns.** The same model continues the same sentence start at step 0, at step 500 and at step 5,000: first random word pieces, then sentences with mixed-up facts, then the training sentences again. A model that knows nothing gives every id the same chance 1/1,025, so its first loss is ln(1,025) = 6.93; the lab model measures 6.95.
2. **Putting the model together.** The input (a table of token vectors plus a table of position vectors), four blocks (attention, then feed-forward, each with a norm and a skip), a final norm and an output table. Weight tying makes the output table the input table: the lab model has 270,976 learned numbers instead of 336,576 (19.5% fewer), and the 50-million-parameter size 49,031,680 instead of 65,415,680 (25.0% fewer). A formula gives the same count as the model.
3. **The training recipe.** AdamW with two groups (weight decay only on the tables and matrices), a learning rate that climbs for the first steps and then glides down to a tenth of its peak, gradient clipping, gradient accumulation (the effective batch 16 x 8 x 1,024 = 131,072 ids per step) and bf16.
4. **Reading the curves.** A healthy start (both curves fall together until step 200, best validation loss 3.2152), memorising (the training loss keeps falling to 0.0585 while the validation loss rises to 4.8683), a learning rate that is too small or too big (a sweep of seven rates), a loss spike (caused on purpose with random targets), and checkpoints with an exact resume. A think slide asks what happens when the training loss falls while the validation loss rises.
5. **How much computing a run needs.** Training FLOPs = 6 x parameters x tokens: 6 x 50,000,000 x 1,000,000,000 = 3.0e+17, which is 50 minutes at an effective 100 TFLOP/s; a speed test of this computer; and the memory of 16 bytes for every parameter.
6. **Many GPUs, and code to read.** Data parallel (DDP), sharded data parallel (FSDP and ZeRO), tensor parallel and pipeline parallel as diagrams, with one real DDP run on two workers. Then a guided tour of three public projects to read next: nanoGPT and nanochat by Andrej Karpathy, and LLMs-from-scratch by Sebastian Raschka.
7. **The code and the lab.** A tour of `model.py` and `train.py`, a live run with samples at the checkpoints, a table of runs in MLflow, the 28 tests, and a lab question: how much computing does a 100-million-parameter model need for 2 billion tokens, and how many steps is that at an effective batch of 262,144 ids?

Lesson 11 turns a trained base model into an assistant.

## Folder map

| Path | What it holds |
|---|---|
| `code/gpt_lab/config.py` | The model sizes (`lab_tiny` for the lab, `small_30m` and `mid_50m` for counting) and the formula for the number of learned numbers |
| `code/gpt_lab/model.py` | The GPT: RMS norm, causal attention, feed-forward, blocks, weight tying, the optimizer groups and text generation |
| `code/gpt_lab/schedule.py` | The learning-rate plan: climb for the warmup steps, then glide down with a cosine curve |
| `code/gpt_lab/data.py` | Reads the lesson 9 shards, holds back the last tenth for validation and cuts batches (inputs and targets one id to the right) |
| `code/gpt_lab/train.py` | The training loop: accumulation, clipping, optional bf16, evaluation, samples, checkpoints and exact resume |
| `code/gpt_lab/tracking.py` | Run logging to CSV files and to MLflow (SQLite store) |
| `code/gpt_lab/compute.py` | The FLOP rule, the time for a given speed and a speed test of this computer |
| `code/gpt_lab/report.py` | Small helpers that save every demo's printed output and numbers next to the code, and draw curves as text |
| `code/gpt_lab/bpe.py` | The byte-level tokenizer from lesson 4, copied so this lesson runs on its own |
| `code/train.py` | Command line for one training run (also `--resume` and `--mlflow`) |
| `code/train_ddp.py` | The same loop on two workers with DistributedDataParallel (started with torchrun) |
| `code/compute_budget.py` | The compute calculator (parameters, tokens, speed, GPUs) |
| `code/demos/` | Nine short demos, `d01` to `d09`, one per idea in the video |
| `code/tests/` | 28 pytest tests |
| `code/worked_examples.py` | Reproduces every small number calculated by hand in the video (NumPy only, no training) |
| `code/run_all.py` | Runs all nine demos, the calculator and the worked examples and saves their output |
| `code/pyproject.toml`, `code/uv.lock` | The project recipe and the exact versions of the recorded run |
| `data/shards/`, `data/pretraining_bpe_1024.json` | The token files and the tokenizer from lesson 9 (the lab trains on these) |
| `data/expected_output/` | The real printed output of every command below, from the recorded run |
| `data/results/` | The numbers behind the demos as JSON, and the logs and samples of the main run (`results/main/`) |

## Run plan

| Mode | What | Cost |
|---|---|---|
| Any laptop or desktop with Python 3.12+ | every demo, the calculator, the training run and the tests in this folder (the CPU is enough) | free |
| Runs offline | everything here runs without a download after `uv sync` (the shards are in `data/`) | free |
| Shown, not run | the 30-million and 50-million-parameter sizes (the video counts their learned numbers and shows how long they take; the lab trains the small model), FSDP, tensor and pipeline parallel runs (diagrams), bf16 training on a GPU, and Weights & Biases (the same idea as MLflow, with an account) | GPUs and accounts cost money; reading is free |

The recorded run used the versions listed in `data/expected_output/environment.txt` (torch 2.8.0 for the CPU, NumPy 2.5.5, MLflow 3.18.0, pytest 9.2.0, uv 0.13.8 and CPython 3.13.18).

## Setup

Install [uv](https://docs.astral.sh/uv/), then from the `code/` folder:

```bash
cd code
uv sync                       # creates .venv and installs NumPy, PyTorch and pytest from uv.lock
uv sync --group tracking      # adds MLflow (needed for demo 9 and for --mlflow)
```

On Linux the default PyTorch download is large because it also carries the GPU libraries. If disk space is short, install the CPU build of PyTorch first (see pytorch.org) and then run the demos with `python` inside the `.venv`.

## Run it

```bash
uv run python worked_examples.py                    # the hand calculations from the video (NumPy only, start here)
uv run python -m demos.d01_assemble                 # count the learned numbers, weight tying, shapes, the first loss
uv run python -m demos.d02_recipe                   # the learning-rate plan, accumulation, clipping, bf16 and the two AdamW groups
uv run python -m demos.d03_train_main               # the main run: 5,000 steps, curves, samples (about two minutes)
uv run python -m demos.d04_lr_sweep                 # seven peak learning rates, 300 steps each
uv run python -m demos.d05_loss_spike               # bad data on purpose, with and without clipping
uv run python -m demos.d06_checkpoint_resume        # stop at step 100, resume, get the same numbers
uv run python -m demos.d07_compute_budget           # 6 x parameters x tokens and a speed test
uv run python -m demos.d08_ddp_run                  # one run on two workers (torchrun, gloo)
uv run python -m demos.d09_mlflow_table             # the runs of the experiment as a table (needs demos 3 and 4 first)
uv run python compute_budget.py --params 50e6       # the calculator (also --tokens, --tflops, --gpus)
uv run python train.py --out runs/main              # one training run from the command line
uv run python train.py --out runs/main --resume runs/main/ckpt_01000.pt   # continue a stopped run
uv run torchrun --nproc_per_node=2 train_ddp.py --steps 300              # the two-worker run by hand
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db                  # look at the runs in a browser (http://127.0.0.1:5000)
uv run pytest -v                                    # 28 tests
uv run python run_all.py                            # all demos in one go; saves outputs to data/
```

## What you should see

The files in `data/expected_output/` hold the complete output. This is the output of the recorded run. Lines about seconds, speeds and days at this computer's speed (demo 2 and demo 7) change from computer to computer. Every count, FLOP number and learning-rate value is plain arithmetic and repeats exactly. The loss values come from one recorded run; another computer or PyTorch version can differ in the later decimals.

```text
$ uv run python -m demos.d01_assemble
the lab model: vocabulary 1025, window 64, width 64, 4 blocks, 4 heads, hidden 176

learned numbers by part:
  input table                    (1025, 64)     65,600
  position table                   (64, 64)      4,096
  block: attention qkv            (192, 64)     12,288
  block: attention proj            (64, 64)      4,096
  block: feed-forward gate        (176, 64)     11,264
  block: feed-forward up          (176, 64)     11,264
  block: feed-forward down        (64, 176)     11,264
  block: two norms                  (2, 64)        128
  all 4 blocks                                 201,216
  final norm                          (64,)         64
  output table                   (1025, 64)          0   (the input table again: counted once)

real count     : 270,976
formula count  : 270,976   (same: True)

weight tying:
  output table is the input table object: True  (same memory: True)
  learned numbers tied 270,976  untied 336,576  saved 65,600 (19.5%)
  after changing row 7 of the input table, row 7 of the output table changed too: True

shapes in a forward pass:
  ids (8, 64) -> scores (8, 64, 1025)   (batch, positions, one score per id)

the first loss, before any learning:
  mean loss over 20 batches = 6.9505   ln(1025) = 6.9324

the bigger sizes (counted, not trained):
  small_30m  width 384, 10 blocks, vocabulary 32,000: 30,384,000 learned numbers (formula 30,384,000); without tying 42,672,000
             memory for the weights alone in float32: 122 MB
  mid_50m    width 512, 10 blocks, vocabulary 32,000: 49,031,680 learned numbers (formula 49,031,680); without tying 65,415,680
             memory for the weights alone in float32: 196 MB
```

```text
$ uv run python -m demos.d02_recipe
1. THE LEARNING-RATE PLAN (warmup, then cosine glide to one tenth of the peak)
   video plan: peak 0.0006, warmup 500, 5000 steps
     step 0: 1.20e-06   step 250: 3.01e-04   step 499: 6.00e-04   step 500: 6.00e-04   step 2750: 3.30e-04   step 4999: 6.00e-05
   lab plan: peak 0.003, warmup 100, 5000 steps
     step 0: 3.00e-05   step 50: 1.53e-03   step 99: 3.00e-03   step 100: 3.00e-03   step 2550: 1.65e-03   step 4999: 3.00e-04

   the video plan as a chart (learning rate in units of 1e-4, against step):
     6.00 |      *********                                             
          |     *         *******                                      
          |     *               ******                                 
          |    *                     *****                             
          |   **                          *****                        
     2.67 |  *                                *****                    
          |  *                                    ******               
          | *                                          *******         
          | *                                                 *********
     0.00 |*                                                           
          +------------------------------------------------------------
           step 0                                      step 4950

2. GRADIENT ACCUMULATION: 2 small batches of 8 windows (each loss divided by 2) against 1 batch of 16 windows
   largest difference between the two gradients: 3.73e-09  (rounding only)  same: True

3. GRADIENT CLIPPING on the real gradient of that batch
   norm before clipping 0.5053; with a largest allowed norm of 0.1 the norm after is 0.1000  (factor 0.198 on every number)

4. bf16: the forward pass in bfloat16, the weights in float32
   weights dtype: torch.float32   scores dtype inside autocast: torch.bfloat16
   loss float32 6.9521   loss bfloat16 6.9521   largest difference between the scores 0.0052
   (bfloat16 keeps float32's range with fewer digits; one forward pass took 3.8 ms in float32 and 11.0 ms in bfloat16 on this CPU)

5. THE TWO ADAMW GROUPS
   decayed (tables and matrices)    22 tensors,  270,400 numbers, weight decay 0.1
   not decayed (norm weights)        9 tensors,      576 numbers, weight decay 0.0
```

```text
$ uv run python -m demos.d03_train_main
model: 4 blocks, width 64, 1025 ids -> see demo 1 for the count
recipe: AdamW (weight decay 0.1, betas (0.9, 0.95)), peak learning rate 0.003, warmup 100 steps, cosine decay to 0.0003, clip 1, 5000 steps
batch: 8 windows x 2 accumulation steps x 64 ids = 1,024 ids per step
data: 6,677 ids to train on, 742 ids held back; 0.025 training ids for every learned number (the rule of lesson 9 asks for 20)
      one pass over the training ids takes 6.5 steps, so 5000 steps read them 767 times

curves (every number is the loss on the same fixed windows each time):
  step     lr        train loss   val loss   val web   val clinical   grad norm
      0  0.00e+00      6.9469     6.9415    6.9455        6.9356          -
     50  1.50e-03      5.7971     5.8834    5.8898        5.8738      0.506
    100  3.00e-03      3.9754     4.4528    4.7963        3.9375      0.856
    150  3.00e-03      2.2447     3.3569    4.4943        1.6508      0.839
    200  3.00e-03      1.4165     3.2152    4.6640        1.0420      1.269
    300  2.99e-03      0.4888     3.4061    5.4160        0.3914      1.354
    500  2.96e-03      0.2392     4.2085    6.7982        0.3241      1.143
   1000  2.78e-03      0.1614     4.8448    7.7878        0.4303      0.658
   2000  2.12e-03      0.1149     5.0195    8.1230        0.3642      0.482
   3000  1.27e-03      0.0838     5.0431    8.1553        0.3748      0.475
   4000  5.69e-04      0.0682     4.9656    8.0039        0.4083      0.251
   5000  3.00e-04      0.0585     4.8683    7.8521        0.3927      0.233

best validation loss 3.2152 at step 200; at step 5000 it is 4.8683 while the training loss is 0.0585
gap between validation and training loss at the end: 4.81

chart: T = training loss, V = validation loss
    7.00 |V                                                           
         |                                                            
         | V                                                          
         |            VVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV
         | V    VVVVVV                                                
         | T  VV                                                      
    3.18 |  VVV                                                       
         |  T                                                         
         |                                                            
         |  T                                                         
         |   TT                                                       
    0.00 |     TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT
         +------------------------------------------------------------
          step 0                                      step 5000

samples of text after steps 0, 500 and 5000 (prompt 'The ', 60 new ids, temperature 0.8, top 40):
  step    0 (validation loss 6.94): The ?mal lives? fileisf giraffe_ feetBIRBIPHON eee helpsom warm warm feedad hedgeh November A kn The medicines nurv as? orantooP foodentBna?eylephany Africaeaver world world Eur Eur where year March 1 record? grasslands place? ask
  step  500 (validation loss 4.21): The Turtle lives in the Americas. It carries leaf pieces underground to grow a fungus. A worker ant is smaller than a finger ant is smallernail. /  /  / Colonies have a qu
  step 5000 (validation loss 4.87): The rainforests of Central America. It eats insects such as crickets and flies. It has bright green skin, red eyes and orange feet. / By day it sleeps on a leaf with its eyes closed and its feet

the same for the clinic-note prompt 'Patient ' at step 5000:
  Patient job. The queen lays eggs that grow into larvae and then into adults. A leaf-cutter ant can carry a piece of leaf much heavier than itself. / If you would like to know more about the leaf-

log files copied to data/results/main/ (5,000 training rows, 101 evaluation rows)

MLflow experiment 'gpt-lab' (sqlite:///mlflow.db), runs so far:
  main         evaluations logged 101   last validation loss 4.8683
  open the web page with:  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

```text
$ uv run python -m demos.d04_lr_sweep
300 steps, warmup 30, cosine decay to one tenth, clip 1.0; every run starts from the same numbers and sees the same batches

  peak lr   train loss at 100   at 300   best val loss (step)   largest grad norm
    1e-04              6.5139   6.1564      6.2054 (300)              1.42
    3e-04              5.9811   5.1825      5.3610 (300)              1.51
    1e-03              4.8852   3.1047      3.8002 (300)              5.14
    3e-03              4.1632   1.5907      3.1011 (300)            208.39
    1e-02              4.7227   2.7085      3.6686 (300)             32.83
    3e-02              4.8780   3.4666      4.1711 (300)              1.25
    1e-01              5.5679   4.0521      4.5537 (300)              4.28

reading the table:
  lowest training loss at step 300: peak learning rate 0.003 (1.5907)
  below it the steps are too small: at 0.0001 the loss is still 6.16 at step 300
  above it the steps are too big: at 0.1 the loss is 4.05 at step 300

chart of the training loss (letters a to g follow the rates from small to large):
    7.00 |g         a                                                 
         |          b         a         a        a         a         a
         |          g         g         b                             
         |          e         f         g        b         b         b
         |                    e         f        g         g          
         |                              e        f         f         g
    3.18 |                                       e         e         f
         |                              d                            e
         |                                       d         d          
         |                                                           d
         |                                                            
    0.00 |                                                            
         +------------------------------------------------------------
          step 0                                       step 300
  a = 0.0001   b = 0.0003   c = 0.001   d = 0.003   e = 0.01   f = 0.03   g = 0.1
```

```text
$ uv run python -m demos.d05_loss_spike
600 steps; from step 300 the targets are random numbers (bad data) for 1 step or for 20 steps

  bad steps  clipping      loss before  highest loss  largest grad norm  steps to recover  validation loss at 600
          1  clip 1.0             1.04         11.59               5.94                 1                  3.8106
          1  none                 1.53         11.12               6.22                 1                  3.6844
         20  clip 1.0             1.04         11.85               8.05                25                  3.7054
         20  none                 1.53         11.44               6.22                25                  3.4055

the 20-step run, loss around the bad data (c = clip 1.0, n = no clipping):
   12.00 |                    c                                       
         |                    c                                       
         |                    ncc                                     
         |                     cccc                                   
         |                      nncccc                                
         |                            cc                              
    5.45 |                             ccc                            
         |                               ccc                          
         |                                 cnn                        
         |c cnnnnnnnnn n nn n               ccccnn nn n  nnnn        n
         |cccccccccccccccccccc                 ccccccccccccccccccccccc
    0.00 |          c                                                c
         +------------------------------------------------------------
          step 250                                       step 400

reading a loss curve:
  one tall spike that is gone at the next step: one bad batch; note it and carry on
  a rise that lasts for many steps: bad data or a learning rate that is too high; go back to the last checkpoint and look at the data
```

```text
$ uv run python -m demos.d06_checkpoint_resume
run A: 200 steps in one go; final validation loss 4.010660
run B, part 1: stopped after step 100; checkpoint written (3,295 KB: weights, optimizer memory, step, random states)
run B, part 2: resumed from the checkpoint, ran steps 101 to 200; final validation loss 4.010660

steps 101 to 200: 100 training losses compared; largest difference 0.00e+00
final validation loss identical: True

what the checkpoint holds:
  model        32 tensors, 336,576 numbers (the weights)
  opt          AdamW's two running averages for 31 tensors, 541,952 numbers (twice the size of the weights)
  step         100   (the next step to run is step 101)
  batcher_state, torch_rng   the random states, so the resumed run reads the same batches
```

```text
$ uv run python -m demos.d07_compute_budget
1. THE RULE: training FLOPs = 6 x parameters x tokens (2 for the forward pass, 4 for the backward pass)
   lab model, 5,000 steps of 1,024 ids        6 x 270,976 x 5,120,000 = 8.32e+12 FLOPs -> 0.1 seconds at 100 TFLOP/s
   50 million parameters, 20 tokens each      6 x 50,000,000 x 1,000,000,000 = 3.00e+17 FLOPs -> 50.0 minutes at 100 TFLOP/s
   7 billion parameters, 2 trillion tokens    6 x 7,000,000,000 x 2,000,000,000,000 = 8.40e+22 FLOPs -> 26.6 years at 100 TFLOP/s

2. HOW FAST IS THIS COMPUTER? (a few real forward-plus-backward steps)
   lab_tiny       270,976 numbers,   512 ids per step:   0.009 s per step,    60,204 ids/s,   97.9 GFLOP/s
   small_30m   30,384,000 numbers, 1,024 ids per step:   0.720 s per step,     1,422 ids/s,  259.2 GFLOP/s
   mid_50m     49,031,680 numbers, 1,024 ids per step:   0.994 s per step,     1,030 ids/s,  303.0 GFLOP/s

3. THE 50 MILLION PARAMETER RUN (1 billion tokens) AT DIFFERENT SPEEDS
   this computer (measured above)             0.303 TFLOP/s -> 11.5 days
   one GPU at an effective 100 TFLOP/s      100.000 TFLOP/s -> 50.0 minutes
   8 such GPUs                              800.000 TFLOP/s -> 6.2 minutes
   this computer is 330 times slower than the effective 100 TFLOP/s
```

```text
$ uv run python -m demos.d08_ddp_run
command: torchrun --nproc_per_node=2 train_ddp.py --steps 300

2 workers, effective batch 2 x 8 x 2 x 64 = 2,048 ids per step
rank 0: first batch fingerprint 51442f5b, weights at the start 187e7f1de5a99fae
rank 1: first batch fingerprint db49985e, weights at the start 187e7f1de5a99fae
step    1  lr 1.00e-04  rank 0 loss 6.9538  val loss 6.9357
step   50  lr 2.97e-03  rank 0 loss 4.9497  val loss 5.0372
step  100  lr 2.59e-03  rank 0 loss 2.9691  val loss 3.3767
step  150  lr 1.90e-03  rank 0 loss 1.2351  val loss 3.0790
step  200  lr 1.13e-03  rank 0 loss 1.0955  val loss 3.1276
step  250  lr 5.31e-04  rank 0 loss 0.5588  val loss 3.2170
step  300  lr 3.00e-04  rank 0 loss 0.5878  val loss 3.2844
rank 0: weights at the end 90568afabc55b9ce
rank 1: weights at the end 90568afabc55b9ce
all workers hold the same weights: True
```

```text
$ uv run python -m demos.d09_mlflow_table
experiment 'gpt-lab' in sqlite:///mlflow.db

  run name          peak lr   evaluations   train loss   val loss   status
  main                3e-03           101       0.0585     4.8683   FINISHED
  sweep_lr_0.0001     1e-04             7       6.1564     6.2054   FINISHED
  sweep_lr_0.0003     3e-04             7       5.1825     5.3610   FINISHED
  sweep_lr_0.001      1e-03             7       3.1047     3.8002   FINISHED
  sweep_lr_0.003      3e-03             7       1.5907     3.1011   FINISHED
  sweep_lr_0.01       1e-02             7       2.7085     3.6686   FINISHED
  sweep_lr_0.03       3e-02             7       3.4666     4.1711   FINISHED
  sweep_lr_0.1        1e-01             7       4.0521     4.5537   FINISHED

lowest validation loss in the table: sweep_lr_0.003 (3.1011)  (the sweep runs last only 300 steps, 'main' runs 5,000)
```

```text
$ uv run python compute_budget.py --params 50e6
parameters 50,000,000, tokens 1,000,000,000
training FLOPs = 6 x 50,000,000 x 1,000,000,000 = 3.0e+17
at an effective 100 TFLOP/s on 1 GPU(s): 50.0 minutes  (GPU-hours: 0.8)
memory for weights and optimizer at 16 bytes per parameter: 0.8 GB in all
```

```text
$ uv run pytest -v
...
============================== 28 passed in 3.96s ==============================
```

### What `worked_examples.py` reproduces

The video calculates small numbers by hand. `worked_examples.py` prints exactly those numbers using only NumPy and needs no training and no download:

```text
1. THE FIRST LOSS: a model that knows nothing gives every id the chance 1/V, so the loss is ln(V)
   our lab tokenizer  V =   1,025  ->  loss = ln(1025) = 6.9324
   GPT-2              V =  50,257  ->  loss = ln(50257) = 10.8249
   Llama 3            V = 128,256  ->  loss = ln(128256) = 11.7618

2. LEARNED NUMBERS (parameters) and WEIGHT TYING
   parts: input table V x d, position table T x d, per block 4 x d x d (attention) + 3 x d x h (feed-forward) + 2 x d (norms), final norm d
   lab model (V 1,025, T 64, d 64, 4 blocks, h 176)
      input table 1,025 x 64 = 65,600   everything else = 205,376
      tied (one table): 270,976   untied (two tables): 336,576   tying saves 65,600 = 19.5% of the untied model
   50M model (V 32,000, T 1,024, d 512, 10 blocks, h 1,408)
      input table 32,000 x 512 = 16,384,000   everything else = 32,647,680
      tied (one table): 49,031,680   untied (two tables): 65,415,680   tying saves 16,384,000 = 25.0% of the untied model

3. EFFECTIVE BATCH SIZE
   16 windows x 8 accumulation steps x 1,024 ids = 131,072 ids per optimizer step
   to read 1,000,000,000 ids at 131,072 per step: 1,000,000,000 / 131,072 = 7,629.4 -> 7,630 steps
   our lab: 8 windows x 2 accumulation steps x 64 ids = 1,024 ids per optimizer step

4. LEARNING-RATE PLAN: peak 6e-4, warmup 500 steps, 5,000 steps in all, floor 6e-5 (one tenth of the peak)
   climb:  lr = peak x (step + 1) / warmup          glide: lr = floor + 0.5 x (peak - floor) x (1 + cos(pi x progress))
   step     0  (warmup         )  lr = 1.200e-06
   step   249  (warmup         )  lr = 3.000e-04
   step   499  (warmup         )  lr = 6.000e-04
   step   500  (progress 0.000 )  lr = 6.000e-04
   step  1625  (progress 0.250 )  lr = 5.209e-04
   step  2750  (progress 0.500 )  lr = 3.300e-04
   step  3875  (progress 0.750 )  lr = 1.391e-04
   step  4999  (progress 1.000 )  lr = 6.000e-05

5. GRADIENT CLIPPING (largest allowed norm 1.0)
   gradient [3.0, 4.0]  norm = sqrt(3^2 + 4^2) = 5.0  factor = min(1, 1.0 / 5.0) = 0.2  ->  [0.6, 0.8]
   gradient [0.3, 0.4]  norm = sqrt(0.3^2 + 0.4^2) = 0.5  factor = min(1, 1.0 / 0.5) = 1.0  ->  [0.3, 0.4]

6. ONE ADAMW STEP (learning rate 0.1, beta1 0.9, beta2 0.95, weight decay 0.1, first step)
   numbers [1.0, 2.0], gradients [0.5, -2.0]
   m = (1 - 0.9) x g = [0.05, -0.2]    v = (1 - 0.95) x g^2 = [0.0125, 0.2]
   corrected m = m / (1 - 0.9) = [0.5, -2.0]    corrected v = v / (1 - 0.95) = [0.25, 4.0]
   update = m / (sqrt(v) + eps) = [1.0, -1.0]   (both are +1 or -1: a gradient 4 times bigger moves the number just as far)
   new number = w x (1 - lr x wd) - lr x update = [0.89, 2.08]

7. GRADIENT ACCUMULATION: 4 small batches of 2 examples = 1 batch of 8
   one batch of 8: gradient = -79.2500
   four batches of 2, each divided by 4: [-1.375, -9.125, -22.625, -46.125]  sum = -79.2500
   same gradient: True   (we divide each small loss by 4 so the sum is an average, not 4 times too big)

8. COMPUTE BUDGET: training FLOPs = 6 x parameters x tokens  (2 for the forward pass, 4 for the backward pass)
   6 x 5e+07 x 1e+09 = 3e+17 FLOPs
   at an effective 100 TFLOP/s: 3e+17 / 1e+14 = 3,000 s = 50 minutes
   our lab: 6 x 270,976 x 5,120,000 = 8.32e+12 FLOPs

9. MEMORY FOR TRAINING: weights 2 + gradients 2 + float32 master copy 4 + Adam m 4 + Adam v 4 = 16 bytes per parameter
   50 million parameters                   0.8 GB in all,     0.8 GB on each GPU
   7 billion parameters                  112.0 GB in all,   112.0 GB on each GPU
   7 billion parameters over 8 GPUs      112.0 GB in all,    14.0 GB on each GPU

10. DATA PARALLEL (DDP): two workers, two different batches, one averaged gradient
   worker 1 gradient [0.2, -0.4], worker 2 gradient [0.6, 0.0] -> average [0.4, -0.2] (every worker applies this same average)
   effective batch = 16 windows x 8 accumulation steps x 2 workers x 1,024 ids = 262,144 ids per optimizer step

11. THE LAB DATA AGAINST THE 20-IDS-PER-PARAMETER RULE
   ids per parameter we have: 6,677 / 270,976 = 0.025
   ids the rule asks for: 20 x 270,976 = 5,419,520  (812 times more than we have)
```

### What the main run saved

`data/results/main/` holds the three files that demo 3 writes for the main run:

- `train_log.csv`: one row for every step (step, learning rate, loss, gradient norm, ids seen, seconds);
- `eval_log.csv`: one row every 50 steps (training loss, validation loss, and the validation loss on web text and on clinic notes separately);
- `samples.txt`: text written after steps 0, 500, 1000 and so on up to 5,000, for a web-text prompt and a clinic-note prompt.

## Lab question

A 100-million-parameter model reads 2 billion tokens on workers that each reach an effective 100 TFLOP/s. How many FLOPs does the run need, how long does it take on one worker, how many optimizer steps are that at an effective batch of 16 windows x 8 accumulation steps x 2 workers x 1,024 ids, and how much memory do the weights and the optimizer need at 16 bytes for every parameter? Work it out by hand first, then check it:

```bash
uv run python compute_budget.py --params 100e6 --tokens 2e9 --tflops 100
```

The calculator prints 1.2e+18 FLOPs, 3.3 hours on one worker and 1.6 GB. The steps are 2,000,000,000 / 262,144 = 7,629.4, so 7,630.

Two more ideas to try with the main run: give `train.py` another peak learning rate (`--peak-lr 1e-2`) and compare its curves with the recorded run, and shorten the run (`--max-steps 300`), then read its `eval_log.csv` to see where the validation loss is lowest.

## Honest notes

- **The lab text is tiny on purpose.** The lab trains on the lesson 9 shards: 6,677 ids to train on and 742 held back. That is 0.025 ids for every learned number, while the rule of lesson 9 asks for 20 (5,419,520 ids, 812 times more than we have). So the model memorises its text: the validation loss is best at step 200 and then rises while the training loss keeps falling. We show it as a lesson in reading curves. A run with enough data keeps both curves falling for much longer.
- **The text is invented.** The web pages and clinic notes of lesson 9 are made up, and the samples at step 5,000 repeat sentences from them. Nothing here is medical advice.
- **The loss spikes are caused on purpose.** Demo 5 replaces the targets by random numbers for 1 or 20 steps and labels the result. In this small model the runs with and without clipping end close together (demo 5 prints both). Real spikes come from bad batches or a learning rate that is too high, and the first step is to look at the data and go back to the last checkpoint.
- **The sweeps are short.** Each of the seven runs in demo 4 lasts 300 steps, so the best rate there (0.003) is the best for 300 steps and could differ for 5,000.
- **The lab rate and the video rate differ.** The lab model peaks at 0.003 because a very small model tolerates a large rate. The recipe of the video (peak 6e-4, warmup 500, 5,000 steps) is the plan for the 50-million-parameter size; `worked_examples.py` and demo 2 compute its steps, and the lab run uses the 0.003 plan.
- **The speed of 100 TFLOP/s is a round example.** It stands for a well-used GPU and is the figure behind "50 minutes". This computer measured 0.303 TFLOP/s in demo 7, which is why the same run would take 11.5 days here. The speed-up of bf16 on a GPU is described in the video and not measured here; on this CPU the bf16 forward pass of demo 2 was slower than float32.
- **The multi-worker run shows how, not how fast.** Demo 8 starts two workers on one CPU with the "gloo" backend. They share the same cores, so there is no speed-up; the point is that both workers end with the same weights. The checksums differ from computer to computer; what counts is that the two are equal.
- **The 30-million and 50-million-parameter models are counted, not trained.** Demo 1 builds them to count their learned numbers (30,384,000 and 49,031,680) and the memory of their weights; training them takes a GPU.
- **FSDP, tensor parallel, pipeline parallel, nanoGPT, nanochat, LLMs-from-scratch and Weights & Biases are described, not run.** The video draws the parallel methods and tours the three public projects from their public repositories; check their pages for the current state. MLflow is the tracker used in the lab, with a SQLite store (`mlflow.db`, which stays on your computer).
- **Versions.** `pyproject.toml` allows PyTorch 2.5 up to 2.8; the recorded run used 2.8.0 and newer versions were not tried.
