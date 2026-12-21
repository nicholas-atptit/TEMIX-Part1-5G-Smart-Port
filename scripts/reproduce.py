"""Generate all TEMIX Part 1 analytical tables, figures and pqos_predictions.csv.

One documented command reproduces every submitted table, figure and the
prediction CSV from the sealed Candidate_Package.zip and pinned environment.

    .\\.venv-task3\\Scripts\\python.exe -B scripts/reproduce.py --all

Order is fixed because each stage is built on the verified outputs of the
previous stage:

    1  Task 1  data audit layer          -> outputs/task1, data/audited
    2  Task 2  connectivity feasibility  -> outputs/task2
    eda Exploratory analysis             -> outputs/eda, reports/
    3  Task 3  predictive QoS            -> outputs/task3, data/task3,
                                            deliverables/task3_model.joblib,
                                            deliverables/pqos_predictions.csv
    verify Task 3 independent verification (read-only audit addendum)

Each stage re-verifies the sealed archive and every prior manifest hash
before publishing, and every frame is written through a temporary staging
directory before being moved into place.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGE_SCRIPT = {"1": "run_task1.py", "2": "run_task2.py", "eda": "run_eda.py", "3": "run_task3.py"}
ORDER = ("1", "2", "eda", "3")


def run(script: str, verify_repeat: bool) -> None:
    extra = ["--verify-repeat"] if verify_repeat and script != "verify_task3.py" else []
    print(f"\n=== TEMIX stage: {script} ===", flush=True)
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / script), *extra],
                   cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("1", "2", "eda", "3"),
                        help="Run a single stage (default when neither --all nor --task is given: task 3)")
    parser.add_argument("--all", action="store_true",
                        help="Run Task 1, Task 2, EDA, Task 3, then the Task 3 verification in order")
    parser.add_argument("--verify-repeat", action="store_true",
                        help="Run each stage twice in clean staging directories and compare bytes")
    args = parser.parse_args()

    if args.all:
        for stage in ORDER:
            run(STAGE_SCRIPT[stage], args.verify_repeat)
        run("verify_task3.py", args.verify_repeat)
        print("\nAll TEMIX Part 1 tables, figures and pqos_predictions.csv regenerated.", flush=True)
        return

    stage = args.task or "3"
    run(STAGE_SCRIPT[stage], args.verify_repeat)
    if stage == "3":
        run("verify_task3.py", args.verify_repeat)


if __name__ == "__main__":
    main()
