# Environment report

The pinned reproduction was verified with CPython 3.13.5 on Windows x64. The
analysis code uses portable Python APIs and repository-relative paths.

Runtime and package pins are declared by the recursive requirements files:

- `requirements-task2.txt`
- `requirements-eda.txt`
- `requirements-task3.txt`

`scripts/run_task3.py` and `scripts/verify_task3.py` check that the active
isolated environment matches every pin in the recursive requirements chain. The
producer versions used for each published artifact are recorded in the stage
manifests under `outputs/*/artifact_manifest.csv`.

`scripts/reproduce.py --all` requires only the tracked sealed archive and the
pinned Python packages. It uses local CPU execution and does not call a network
service.
