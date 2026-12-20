"""Demo 9 - distillation: a small student learns from a bigger teacher.

What it does: takes the fine-tuned model (271,168 learned numbers) as the teacher and trains three students of about 100,000 learned numbers (2 blocks,
width 48) from the same base-free start: (1) on the human answers, (2) on the teacher's own answers, (3) on the teacher's whole probability lists (KL).
All three see the same questions for the same number of steps. It scores the students on the held-out questions and on how often they write the same
answer as the teacher.
What it needs: PyTorch. About thirty seconds on a laptop CPU.
What to expect: the students are smaller than the teacher and behave like it where the teacher is right; the table shows what each way of teaching adds.
Run it: python -m demos.d09_distillation
"""
import torch

from chat_lab.caredesk import items_of, sft_examples
from chat_lab.distill import distill_train, student_config, teacher_answers
from chat_lab.evaluate import pass_rate, spec_scores
from chat_lab.model import GPT
from chat_lab.report import run_and_save, save_results
from chat_lab.sft import answer_all
from chat_lab.stages import get_sft, get_tokenizer


def main():
    tok = get_tokenizer()
    teacher, _ = get_sft()
    teacher.eval()
    examples = sft_examples()
    test = items_of("test")
    t_ans = answer_all(teacher, tok, test)
    t_score = spec_scores(teacher, tok, test)
    n_student = GPT(student_config()).count_params()
    print(f"teacher: {teacher.count_params():,} learned numbers; students: {n_student:,} ({n_student / teacher.count_params():.0%} of the teacher)")
    print(f"teacher on the held-out questions: R1-R6 pass rate {pass_rate(t_score):.0%}\n")
    teacher_pairs = teacher_answers(teacher, tok, [q for q, _ in examples])
    rows = {}
    print(f"{'student learns from':<30}{'final loss':>11}{'R1-R6 pass (test)':>19}{'same answer as teacher':>24}")
    for name, mode, data in (("human answers", "labels", examples), ("teacher's answers", "teacher", teacher_pairs), ("teacher's probabilities", "soft", examples)):
        torch.manual_seed(0)
        student = GPT(student_config())
        loss = distill_train(student, tok, data, mode=mode, teacher=teacher, steps=600, peak_lr=3e-3)
        answers = answer_all(student, tok, test)
        score = spec_scores(student, tok, test)
        same = sum(a[0] == b[0] for a, b in zip(answers, t_ans)) / len(test)
        rows[name] = {"loss": loss, "pass": pass_rate(score), "same_as_teacher": same}
        print(f"{name:<30}{loss:>11.4f}{pass_rate(score):>19.0%}{same:>24.0%}")
    save_results("d09_distillation", {"teacher_pass": pass_rate(t_score), "student_params": n_student, "rows": rows})


if __name__ == "__main__":
    run_and_save("d09_distillation", main)
