"""train.py - pretrain a small GPT on the lesson 9 shards from the command line.

What it does
    Builds the GPT of gpt_lab/model.py (the size you pick with --preset), trains it on the token shards in ../data/shards with the
    recipe of the video (AdamW, warmup plus cosine learning rate, gradient accumulation, gradient clipping, optional bf16) and writes
    logs, samples and checkpoints into a run folder. Add --mlflow to log the run to MLflow as well.

What it needs
    PyTorch and NumPy (uv sync). MLflow only with --mlflow (uv sync --group tracking). The CPU is enough for the lab size.

What to expect
    Run:  uv run python train.py --out runs/main
    It prints a line every 100 steps: step, learning rate, training loss, validation loss, gradient norm and ids per second. At step 0
    the loss is about 6.93 (that is ln 1025). A sample of text is written at steps 0, 500, 1000, ... into runs/main/samples.txt.
    Resume a stopped run with:  uv run python train.py --out runs/main --resume runs/main/ckpt_01000.pt
"""
import argparse
from dataclasses import fields
from pathlib import Path

from gpt_lab.bpe import ByteBPE
from gpt_lab.config import PRESETS
from gpt_lab.train import TOKENIZER_PATH, RunConfig, train


def build_parser():
    """The command-line options: one for every field of RunConfig that is worth changing, plus the model preset."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preset", default="lab_tiny", choices=["lab_tiny"], help="model size (the 30 and 50 million sizes are for counting, not for this CPU run)")
    parser.add_argument("--out", default="runs/main", help="folder for logs, samples and checkpoints")
    parser.add_argument("--run-name", default=None, help="name shown in MLflow (default: the folder name)")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--peak-lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.0, help="share of values switched off while training (0 = off)")
    parser.add_argument("--clip", type=float, default=1.0, help="largest gradient norm (0 = no clipping)")
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--bf16", action="store_true", help="forward pass in bfloat16")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", default="", help="path of a checkpoint to continue from")
    parser.add_argument("--mlflow", action="store_true", help="also log to MLflow (sqlite:///mlflow.db)")
    return parser


def main(argv=None):
    """Parse the options, train, and print where the files went."""
    args = build_parser().parse_args(argv)
    cfg = PRESETS[args.preset].with_changes(dropout=args.dropout)
    names = {f.name for f in fields(RunConfig)}
    values = {k: v for k, v in vars(args).items() if k in names and k not in ("run_name", "resume_from")}
    run_cfg = RunConfig(**values, run_name=args.run_name or Path(args.out).name, out_dir=args.out, resume_from=args.resume)
    tokenizer = ByteBPE.load(TOKENIZER_PATH)
    history = train(cfg, run_cfg, tokenizer=tokenizer)
    print(f"done: {history['last_step']} steps in {history['seconds']:.1f} s; files are in {args.out}/")


if __name__ == "__main__":
    main()
