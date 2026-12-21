# TEMIX Part 1 — 5G Smart Port Feasibility and Predictive QoS

Submission repository for **Part 1** of the TEMIX technical assessment: a 5G
connectivity feasibility study for remotely operated cranes at a container
terminal in Vietnam (synthetic 14-day campaign, 12 probe devices), plus an
AI early-warning model for uplink degradation and a two-page competition-style
proposal.

Part 2 (research presentation on billion-record tables and crawling) is
delivered separately and is not part of this repository.

---

## 1. Official scope

Source: `source/Candidate_Package/Part1_5G_Smart_Port/README_CANDIDATE.md`
(retained verbatim from the sealed candidate package).

| Work | Deliverable |
|---|---|
| Task 1 (20%) | Campaign profile; every data and campaign-design issue with evidence, cause and handling; which technology comparisons are fair |
| Task 2 (30%) | Feasibility per device type x technology using UL time availability, RTT at the required percentile, link losses; where and when it fails; sample sufficiency for 99.9/99.99% targets; recommendation per device type |
| Task 3 (25%) | NR_SA quay-crane early warning from the previous 60 s of history: P(UL < 30 Mbps in the next 10 s or link lost); leakage-free labels; PR-AUC and recall at a fixed false-alarm rate against a simple baseline; drivers |
| Task 4 (15%) | Two-page WIC-style proposal: Vietnamese context, users and evidence to collect, architecture, 5G vs 4G/Wi-Fi, fallback, safety/ethics/accountability, pilot KPIs |
| Communication (10%) | Clear limitations and reproducibility |

**Deliverable limits:** report at most 5 pages, proposal exactly 2 pages,
slides at most 8.

---

## 2. Submission artifacts (`submission/`)

| File | What it is | Size check |
|---|---|---|
| `TEMIX_Part1_Report.pdf` | Tasks 1–3 + feasibility table, with LaTeX source | **3 pages** (limit 5) |
| `TEMIX_Part1_Report.docx` | Same content, editable | - |
| `TEMIX_Part1_Proposal.pdf` | Task 4 two-page proposal | **2 pages** |
| `TEMIX_Part1_Proposal.docx` | Same content, editable | - |
| `TEMIX_Part1_Slides.pdf` | 10-minute presentation | **8 slides**, 16:9 |
| `TEMIX_Part1_Slides.pptx` | Same deck, editable, with speaker notes | 8 slides |
| `pqos_predictions.csv` | Official Task 3 prediction file, one row per query | 3,455 rows + header |

`pqos_predictions.csv` has header `query_id,p_drop`, is ordered as in
`pqos_queries.csv`, and is byte-identical in `submission/` and `deliverables/`.

```
SHA-256  4e263826720f24fbeec6d2a7d8b5d3ce395d1fd59be68f33ccaa34ba6a116f39
```

The LaTeX sources are in `docs/latex/` (`TEMIX_Part1_Report.tex`,
`TEMIX_Part1_Proposal.tex`, `TEMIX_Part1_Slides.tex`) with the one required
figure in `docs/assets/proposal_architecture.png`.

---

## 3. Directory structure

```
configs/             project, task1, task2, eda, task3 YAML configuration
scripts/             run_task1.py, run_task2.py, run_eda.py, run_task3.py,
                     reproduce.py (the single reproduction entry point),
                     verify_task3.py, verify_submission.py,
                     build_latex_docs.py, build_part1_report.py,
                     build_part1_slides.py, style_docx.py
src/                 analysis modules: task1_data, task2_stats, eda_*,
                     task3_data, task3_pipeline, task3_eval, task3_reporting
tests/               unittest suite (41 tests) including published-value pins
outputs/             generated tables, figures, facts registry and
                     per-stage artifact manifests (task1, task2, eda,
                     task3, part1_report, part1_slides, task3_optimization)
reports/             generated HTML/PDF/XLSX reports for EDA and Task 3
docs/                method and decision documents (TASK1..TASK3, data
                     dictionary, environment report, reuse ledgers)
docs/latex/          LaTeX sources + compiled PDFs for report/proposal/slides
docs/assets/         figure used by the proposal and slides
deliverables/        task3_model.joblib + pqos_predictions.csv
submission/          the seven official submission artifacts
data/audited/        Task 1 audited parquet (regenerated; git-ignored)
data/task3/          Task 3 development parquet (regenerated; git-ignored)
source/Candidate_Package/  extracted, byte-verified candidate package
Candidate_Package.zip      sealed archive (original input, hash-pinned)
```

`data/audited/` and `data/task3/` are deliberately **not** committed: they are
derived intermediates that `scripts/reproduce.py --all` rebuilds from the
tracked sealed archive. Everything else needed to reproduce Part 1 is tracked.

---

## 4. Environment setup

Verified with **CPython 3.13.5 on Windows x64**; the analysis code uses
standard cross-platform libraries and repository-relative paths.

Pinned dependencies are declared in three chained files:

- `requirements-task2.txt` — numpy 2.2.6, pandas 3.0.1, pyarrow 23.0.1,
  scipy 1.16.1, matplotlib 3.10.5, PyYAML 6.0.2, Pillow 11.3.0, ...
- `requirements-eda.txt` — adds `openpyxl 3.1.5`, `pypdf 6.14.2`
- `requirements-task3.txt` — adds `joblib 1.5.2`, `scikit-learn 1.8.0`,
  `lightgbm 4.6.0`, `xgboost 3.2.0`

The easy one-step install is either of:

```
python -m venv .venv-task3
.venv-task3\Scripts\python.exe -m pip install -r requirements-task3.txt
```

```
uv venv .venv-task3 --python 3.13
uv pip install --python .venv-task3/Scripts/python.exe -r requirements-task3.txt
```

Only to **rebuild** the PDF/DOCX/PPTX documents (not needed to regenerate the
data, tables, figures or `pqos_predictions.csv`) you additionally need:
`pdflatex` (TeX Live/MiKTeX), `pandoc`, and the Python packages
`python-docx`, `python-pptx`, `openpyxl`, `pypdf`, `pymupdf`.
`scripts/verify_submission.py` needs `pymupdf`, `pypdf` and `python-docx`.

See `docs/ENVIRONMENT_REPORT.md` for the runtime record and
`requirements-task3.txt` for the recursively pinned dependencies.

---

## 5. Reproduction command

From the repository root, in the pinned environment:

```
python -B scripts/reproduce.py --all
```

On Windows with the venv above:

```
.\.venv-task3\Scripts\python.exe -B scripts/reproduce.py --all
```

This one command rebuilds, in fixed order:

1. **Task 1** data audit → `outputs/task1/`, `data/audited/`
2. **Task 2** connectivity feasibility → `outputs/task2/`
3. **EDA** exploratory analysis → `outputs/eda/`, `reports/`
4. **Task 3** predictive QoS → `outputs/task3/`, `data/task3/`,
   `deliverables/task3_model.joblib`, `deliverables/pqos_predictions.csv`
5. **Task 3 verification** → `scripts/verify_task3.py`

Each stage re-verifies the sealed archive and every prior manifest hash before
publishing, and writes through a staged directory before moving results into
place. The run is deterministic: a second Task 3 pass produced byte-identical
artifacts. The command works on a fresh clone and does not reference the
original local working directory.

### Verification commands

```
python -B scripts/verify_task3.py          # independent Task 3 re-check
python -B scripts/verify_submission.py     # 38 submission checks (needs pymupdf/pypdf/python-docx)
python -B -m unittest discover -s tests -p "test_*.py"   # 41 tests
```

`tests/test_task3.py::PublishedTests` re-hashes the 184-row
`outputs/task3/artifact_manifest.csv` and pins the published numbers and the
locked prediction hash. `scripts/verify_task3.py` independently re-derives the
event metrics from committed inputs and re-hashes every manifest row.

Optional document rebuild (requires pdflatex, pandoc, python-docx,
python-pptx):

```
python -B scripts/build_latex_docs.py report
python -B scripts/build_latex_docs.py slides
python -B scripts/build_part1_report.py
python -B scripts/build_part1_slides.py
```

Latest verified state of this repository, from a clean clone:

- `scripts/reproduce.py --all` → completed, prediction CSV SHA-256 unchanged
- `scripts/verify_task3.py` → passed (185 existing paths, 14,618 anchors)
- `scripts/verify_submission.py` → **38/38** checks passed
- `unittest discover` → **41 tests OK**

---

## 6. Data provenance and integrity

- `Candidate_Package.zip` (8,733,752 B) is the sealed input. Its SHA-256 is
  `c57fa7762d14fa5eb26ec8067b4759f950c5844cf649f7bae8b3b6fb8b176396`.
  All 12 extracted members are byte-verified against the archive on every run.
- The zip is stored unmodified; `.gitattributes` sets `* -text` so Git applies
  no end-of-line conversion to any file. Candidate data line endings (mixed
  CRLF/LF) are preserved exactly.
- Every generated table and figure is recorded with size and SHA-256 in the
  four stage manifests (`outputs/task1|task2|eda|task3/artifact_manifest.csv`).

---

## 7. Key results (as published)

**Data audit.** 840 sessions (538 completed, 35 aborted, 267 held out),
329,524 raw campaign measurement rows, 3,455 queries, 0 conflicting keys,
24,827 negative one-way-delay rows and 22,872 suspect uplink rows flagged.
12 probe devices; 2 macro sites and 8 Wi-Fi 6 APs.

**Feasibility (12 device-type × technology cells).** Two of twelve cells met
both observed service thresholds: quay-crane Wi-Fi 6 (**99.86%** uplink
availability, **40.0 ms** at P99.9) and yard-crane 5G SA (**99.98%**,
**45.0 ms** at P99.9). Quay-crane 5G SA reached 83.44% uplink availability at
60.4 ms and fails the UL floor; every AGV cell misses the 30 ms P99.99 bound,
the best being 5G SA at 182.3 ms. No cell has enough independent tail exposure
to verify a 99.9% or 99.99% guarantee, so these are pilot candidates, not SLA
evidence.

**Predictive QoS.** Locked model M2 (logistic regression, full feature group,
raw calibration) over 278 features. Average precision **0.300** on the held-out
three-day block versus **0.072** for the engineering-rule baseline M1 (0.053 for
the trivial base rate M0). At a common 4.99% false-positive rate, recall is
**35.19%** versus **8.10%** for M1. At the locked operating threshold, recall is
**37.72%** at an actual FPR of **6.10%** (M1: 7.34% at 4.08%). Positive labels:
2,314 anchors in 316 episodes over 39,945 negatives and 662 unresolved,
42,921 healthy anchors of 74,628 complete-history seconds. Event attribution:
477 episodes with observed onset, **133** with at least one eligible anchor in
the prior 10 s; under first-hit attribution **103** of those have an assigned
opportunity and **81** have an opportunity at exactly 10 s; 50 detected, 29
timely (6.08%), 53 missed with an assigned opportunity, 344 with no eligible
anchor. False alarms: 830 one-second alarms in 253 clusters over 4.0 labelled
session-hours (63.2 clusters/hour).

**Tuning history.** The model-selection record covers 300 Optuna trials
(186 completed, 114 pruned, 0 failed): M4 147/93, M3 22/18, M2 17/3. The
summary and per-model statistics ship in `outputs/task3_optimization/`
(`OPTIMIZATION_SUMMARY.md`, `model_comparison.csv`, `seed_summary.csv`,
`best_params.json`); the raw trial table, seed results and Colab checkpoint
archive are excluded as large binary intermediates and are not required to
reproduce the locked model.

The authoritative numbers are in `outputs/part1_report/facts.json` and
`outputs/task3/event_metric_reconciliation.csv`.

---

## 8. Assumptions

- All campaign data is synthetic and represents a simulated terminal; the
  evaluation reflects that campaign only, not a live port.
- Timestamps in `measurements.csv.gz` and `sessions.csv` are local time
  (UTC+7); every other source was checked separately.
- No network slicing, guaranteed QoS or operator SLA is assumed to exist on a
  public network.
- The model estimates the observable part of the composite target, i.e. the
  event UL < 30 Mbps; session-level link-loss logs do not give a reliable
  start second.
- The 10-second warning is measured from the recording timestamps; in
  operation, acquisition, scoring, decision transport and crane reaction also
  consume time.
- UL units follow the package documentation and were not independently
  re-verified.
- Capacity and feasibility statements are bounded by the campaign's sample
  size; 99.9%/99.99% targets are reported with the sample sufficiency
  analysis, not as guarantees.
- The Task 3 run reflects the campaign's device and NR_SA condition; the
  official queries belong to sessions with hidden end times, so the target on
  the official queries cannot be observed.

---

## 9. Limitations

- The campaign was not designed statistically: uneven per-technology sample
  counts, aborted sessions, and geometry-dependent coverage limit what can be
  claimed per technology.
- Feasibility conclusions hold inside the measured envelope and the stated
  assumptions; extrapolating to another terminal or spectrum plan is not
  supported.
- Task 3 event counts are sensitive to first-hit attribution. 133 episodes
  have an eligible anchor in the prior 10 s, but only 103 carry an assigned
  opportunity under first-hit credit, and 81 can be credited at exactly 10 s.
  Report both numbers together to avoid overstating coverage.
- Only 49 labelled sessions enter the temporal evaluation (14,407 anchors),
  so recall and false-alarm estimates carry wide uncertainty.
- False alarms are counted in one-second clusters over 4.0 labelled
  session-hours; the operating false-alarm cost in a real crane cycle is not
  measured.
- The model does not detect session-level link loss separately; it targets the
  observable UL < 30 Mbps degradation.
- Task 4 was produced as a paper proposal only; no field pilot was run.
- Historical tuning search (300 trials, 186 completed) was run on a Colab
  payload archived in `outputs/task3_optimization/`; the search log is a
  record, not a re-runnable stage of `reproduce.py`.

---

## 10. AI use disclosure

AI assistants were used as development tools:

- **OpenAI Codex** drafted the analysis code and the Task 1–3 reports.
- **Hermes Agent (DeepSeek)** consolidated the reproduction runner, completed
  the reports, proposal and slide deck, and assembled this repository.

Every reported number was recomputed from the audited outputs and registered
in `outputs/part1_report/facts.json`; `scripts/verify_submission.py` re-checks
the rendered files and the prediction-CSV hash. The candidate reviewed the
final text but did not independently recompute the numbers.

See §"AI use" in `docs/latex/TEMIX_Part1_Report.tex` (it also appears in the
report and proposal PDFs).

---

## 11. Reproduction status of this package

Every reported number and generated artifact is produced by the committed
pipeline (`scripts/reproduce.py --all`) from the sealed archive and the pinned
environment. `docs/TASK3_FINAL_VERIFICATION.md` is regenerated by
`scripts/verify_task3.py`, and the locked prediction CSV hash
`4e263826720f24fbeec6d2a7d8b5d3ce395d1fd59be68f33ccaa34ba6a116f39` is
unchanged by the reproduction.
