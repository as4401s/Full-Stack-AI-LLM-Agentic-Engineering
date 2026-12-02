"""tracking.py - keep a run's numbers in files, and (optionally) send them to MLflow too.

What it does
    RunLogger writes two small CSV files into the run folder:
        train_log.csv  one row for every optimizer step: step, learning rate, training loss, gradient norm, ids seen, seconds
        eval_log.csv   one row for every evaluation: step, training loss, validation loss, and the validation loss of each source
    With use_mlflow=True it sends the same numbers to MLflow (an open-source run tracker): the settings as parameters and the
    numbers as metrics with their step number (every evaluation, and every 10th training step). MLflow keeps its data in a small SQLite file (sqlite:///mlflow.db by default).
    list_mlflow_runs() reads the runs back as a small table, the same view the MLflow web page shows.

What it needs
    The standard library. MLflow is only needed when use_mlflow=True (install it with: uv sync --group tracking).

What to expect
    After a run with --mlflow, "uv run mlflow ui --backend-store-uri sqlite:///mlflow.db" opens a page with a line chart for every
    metric and a table of runs that you can sort and compare.
"""
import csv
from pathlib import Path

TRAIN_COLUMNS = ["step", "lr", "loss", "grad_norm", "ids_seen", "seconds"]
EVAL_COLUMNS = ["step", "train_loss", "val_loss", "val_web", "val_clinical"]
MLFLOW_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "gpt-lab"


class RunLogger:
    """Writes train_log.csv and eval_log.csv into out_dir, and mirrors them to MLflow when asked."""

    def __init__(self, out_dir, run_name, params, use_mlflow=False, mlflow_uri=MLFLOW_URI, append=False):
        self.out_dir = Path(out_dir) if out_dir else None
        self.mlflow = None
        mode = "a" if append else "w"
        self._files = {}
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            for name, columns in (("train_log.csv", TRAIN_COLUMNS), ("eval_log.csv", EVAL_COLUMNS)):
                path = self.out_dir / name
                fresh = not (append and path.exists())
                handle = open(path, mode, newline="", encoding="utf-8")
                writer = csv.writer(handle)
                if fresh:
                    writer.writerow(columns)
                self._files[name] = (handle, writer)
        if use_mlflow:
            import mlflow                                           # imported here so the rest works without MLflow installed
            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment(MLFLOW_EXPERIMENT)
            mlflow.start_run(run_name=run_name)
            mlflow.log_params({k: str(v) for k, v in params.items()})
            self.mlflow = mlflow

    def log_train(self, row):
        """Record one optimizer step. row: dict with the TRAIN_COLUMNS keys."""
        if "train_log.csv" in self._files:
            handle, writer = self._files["train_log.csv"]
            writer.writerow([_fmt(row[c]) for c in TRAIN_COLUMNS])
        if self.mlflow and int(row["step"]) % 10 == 0:              # MLflow gets every 10th step: enough for a chart, and quick to write
            for key in ("lr", "loss", "grad_norm"):
                self.mlflow.log_metric(f"train/{key}", float(row[key]), step=int(row["step"]))

    def log_eval(self, row):
        """Record one evaluation. row: dict with the EVAL_COLUMNS keys."""
        if "eval_log.csv" in self._files:
            handle, writer = self._files["eval_log.csv"]
            writer.writerow([_fmt(row[c]) for c in EVAL_COLUMNS])
            handle.flush()
        if self.mlflow:
            for key in EVAL_COLUMNS[1:]:
                self.mlflow.log_metric(f"eval/{key}", float(row[key]), step=int(row["step"]))

    def close(self):
        """Flush and close the files, and end the MLflow run."""
        for handle, _ in self._files.values():
            handle.close()
        if self.mlflow:
            self.mlflow.end_run()


def _fmt(value):
    """Write floats with 5 significant digits so the files stay small."""
    return f"{value:.5g}" if isinstance(value, float) else value


def read_csv_rows(path):
    """Read a log file back as a list of dictionaries of numbers."""
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def list_mlflow_runs(mlflow_uri=MLFLOW_URI):
    """The runs of the lab experiment as a list of (run name, steps logged, last validation loss), newest first."""
    import mlflow
    mlflow.set_tracking_uri(mlflow_uri)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        return []
    rows = []
    for run in client.search_runs([experiment.experiment_id], order_by=["attributes.start_time DESC"]):
        history = client.get_metric_history(run.info.run_id, "eval/val_loss")
        rows.append((run.info.run_name, len(history), history[-1].value if history else float("nan")))
    return rows


def mlflow_run_table(mlflow_uri=MLFLOW_URI):
    """Every run of the lab experiment as a dictionary: name, peak learning rate, steps logged, last training loss and last validation loss.

    This is the same table the MLflow web page shows, ordered by the time the runs started (oldest first).
    """
    import mlflow
    mlflow.set_tracking_uri(mlflow_uri)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        return []
    table = []
    for run in client.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"]):
        val = client.get_metric_history(run.info.run_id, "eval/val_loss")
        tr = client.get_metric_history(run.info.run_id, "eval/train_loss")
        table.append({"name": run.info.run_name, "peak_lr": float(run.data.params.get("peak_lr", "nan")), "evaluations": len(val),
                      "train_loss": tr[-1].value if tr else float("nan"), "val_loss": val[-1].value if val else float("nan"),
                      "status": run.info.status})
    return table
