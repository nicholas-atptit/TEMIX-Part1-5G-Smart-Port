# Task 3 — Execution environment

The locked Task 3 model and official held-out inference run locally on CPU. `scripts/reproduce.py --all` rebuilds the task outputs from tracked inputs and pinned packages; no external service or credential is required.

Actual runtime uses Python 3.13.5, NumPy 2.2.6, pandas 3.0.1, scikit-learn 1.8.0, LightGBM 4.6.0, XGBoost 3.2.0 and PyArrow 23.0.1. Package pins are in [requirements-task3.txt](../requirements-task3.txt). The isolated runtime uses a fixed random seed and one CPU thread.

From an empty environment with access to the pinned wheels, create a virtual environment with Python 3.13.5 and install `requirements-task3.txt`.

```powershell
py -3.13 -m venv .venv-task3
.\.venv-task3\Scripts\python.exe -m pip install -r requirements-task3.txt
.\.venv-task3\Scripts\python.exe -B scripts/reproduce.py --task 3
```

Append `--verify-repeat` for the repeat-build gate. It demands exact bytes for tabular, prediction, chart and report outputs. Exported probabilities are checked against serialized inference at absolute tolerance 1e−12.

The separate exploratory tuning record in `outputs/task3_optimization/` is not part of the locked model or of `scripts/reproduce.py`.
