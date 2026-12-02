"""Demo 8 - one DDP run: two workers, two different batches, one averaged gradient.

What it does: starts train_ddp.py with torchrun on two worker processes (CPU, "gloo" backend) for 300 steps. Both workers start from the
same weights, read different batches, average their gradients every step, and end with identical weights.
What it needs: PyTorch (torchrun comes with it) and a computer that allows two local processes to talk to each other (any laptop does).
What to expect: the first-batch fingerprints of the two workers differ, the starting weights are equal, the loss falls like a single run,
and the final weights are equal on both workers (the checksum values differ from computer to computer; what counts is that the two are equal).
There is no speed-up on a CPU because the workers share the same cores.
Run it: python -m demos.d08_ddp_run
"""
import json
import subprocess
import sys

from gpt_lab.report import RESULTS_DIR, run_and_save, save_results


def main():
    out = RESULTS_DIR / "d08_ddp_workers.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--master_port=29511", "train_ddp.py", "--steps", "300", "--out", str(out)]
    print("command: torchrun --nproc_per_node=2 train_ddp.py --steps 300\n")
    done = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in (done.stdout + done.stderr).splitlines() if ln.startswith(("rank", "step", "all workers", "2 workers"))]
    # the two workers print at the same time, so put their lines in a fixed order: header, starts, steps, ends, verdict
    order = (lambda ln: ln.startswith("2 workers"), lambda ln: "first batch" in ln, lambda ln: ln.startswith("step"),
             lambda ln: "weights at the end" in ln, lambda ln: ln.startswith("all workers"))
    for belongs in order:
        for ln in sorted(ln for ln in lines if belongs(ln)):
            print(ln)
    if done.returncode != 0:
        print(done.stderr[-2000:])
        raise SystemExit("the DDP run failed (see the message above)")
    save_results("d08_ddp_run", json.loads(out.read_text()))
    out.unlink()


if __name__ == "__main__":
    run_and_save("d08_ddp_run", main)
