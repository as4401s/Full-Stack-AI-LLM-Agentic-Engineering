"""Demo 9 - read the MLflow runs back: the table that the MLflow web page shows.

What it does: opens the MLflow database that demos 3 and 4 filled (sqlite:///mlflow.db) and prints one line per run: its name, the peak
learning rate it used, how many evaluations were logged and its last training and validation loss. Run it after demos 3 and 4.
What it needs: MLflow (uv sync --group tracking) and the database from demos 3 and 4.
What to expect: eight runs: "main" (3e-3, 101 evaluations) and the seven runs of the learning-rate sweep (7 evaluations each).
To look at the charts in a browser:  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db  and open http://127.0.0.1:5000
Run it: python -m demos.d09_mlflow_table
"""
import importlib.util

from gpt_lab.report import run_and_save, save_results
from gpt_lab.tracking import mlflow_run_table


def main():
    if importlib.util.find_spec("mlflow") is None:
        print("MLflow is not installed: add it with  uv sync --group tracking  and run demos 3 and 4 again")
        return
    table = mlflow_run_table()
    if not table:
        print("no runs found: run demos 3 and 4 first (python -m demos.d03_train_main, python -m demos.d04_lr_sweep)")
        return
    print("experiment 'gpt-lab' in sqlite:///mlflow.db\n")
    print("  run name          peak lr   evaluations   train loss   val loss   status")
    for r in table:
        print(f"  {r['name']:16s}  {r['peak_lr']:7.0e}   {r['evaluations']:11d}   {r['train_loss']:10.4f}   {r['val_loss']:8.4f}   {r['status']}")
    best = min(table, key=lambda r: r["val_loss"])
    print(f"\nlowest validation loss in the table: {best['name']} ({best['val_loss']:.4f})  (the sweep runs last only 300 steps, 'main' runs 5,000)")
    save_results("d09_mlflow_table", {"runs": table})


if __name__ == "__main__":
    run_and_save("d09_mlflow_table", main)
