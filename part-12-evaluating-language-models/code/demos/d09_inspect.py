"""Demo 9 - our CareDesk eval set as an Inspect task: dataset, solver and scorer in one file.

What it does: builds an Inspect task from code/tasks/caredesk_tasks.jsonl (the dataset), a system prompt plus generation (the
solver) and our rule check (the scorer), then runs it on Qwen2.5 0.5B Instruct. Inspect keeps a full log of every sample, which
"inspect view" opens in a browser.
What it needs: the inspect_ai package (installed by uv) and the open model. A few minutes on a laptop processor.
What to expect: a pass rate close to demo 4's, from the same rules run by a standard tool.
Run it: python -m demos.d09_inspect
"""
import importlib.metadata

from inspect_ai import Task, eval as inspect_eval, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate, system_message

from eval_lab.models import OPEN_MODELS, SYSTEM_PROMPT
from eval_lab.paths import RUNS_DIR, load_results, run_and_save, save_results
from eval_lab.tasks import load_tasks, rule_check


@scorer(metrics=[accuracy(), stderr()])
def caredesk_rules():
    """Inspect scorer: our written rules decide pass or fail."""

    async def score(state: TaskState, target: Target):
        answer = state.output.completion.strip()
        passed, failed = rule_check(state.metadata["checks"], answer)
        return Score(value=CORRECT if passed else INCORRECT, answer=answer, explanation=", ".join(failed) or "all checks passed")

    return score


@task
def caredesk():
    """The CareDesk eval set as an Inspect task."""
    samples = [Sample(input=t["user"], target="", id=t["id"], metadata={"checks": t["checks"], "category": t["category"]})
               for t in load_tasks("caredesk_tasks")]
    return Task(dataset=MemoryDataset(samples), solver=[system_message(SYSTEM_PROMPT), generate()], scorer=caredesk_rules())


def main():
    repo = OPEN_MODELS["qwen"]
    print(f"inspect_ai {importlib.metadata.version('inspect_ai')}, model hf/{repo}\n")
    # do_sample False: always take the most likely next piece (Inspect's local-model default is to sample)
    logs = inspect_eval(caredesk(), model=f"hf/{repo}", model_args={"device": "cpu", "do_sample": False}, max_tokens=80,
                        max_connections=1, display="none", log_dir=str(RUNS_DIR / "inspect_logs"))
    log = logs[0]
    if log.status != "success":
        raise RuntimeError(f"Inspect run ended with status {log.status}: {log.error}")
    metrics = {name: m.value for name, m in log.results.scores[0].metrics.items()}
    samples = len(log.samples)
    passed = sum(1 for s in log.samples if s.scores["caredesk_rules"].value == CORRECT)
    ours = load_results("d04_caredesk_tasks")["qwen"]["stats"]
    print(f"Inspect: {passed}/{samples} pass, accuracy {metrics['accuracy']:.3f} (standard error {metrics['stderr']:.3f})")
    print(f"demo 4 : {ours['correct']}/{ours['total']} pass, same rules, our own runner")
    save_results("d09_inspect", {"passed": passed, "total": samples, **metrics})


if __name__ == "__main__":
    run_and_save("d09_inspect", main)
