# TEMIX Part 1 — 5G Smart Port Feasibility and Predictive QoS

**Author:** Lương Minh Quân ([@nicholas-atptit](https://github.com/nicholas-atptit)).

Submission repository for **Part 1** of the TEMIX technical assessment: a 5G
connectivity feasibility study for remotely operated cranes and AGVs at a
container terminal in Vietnam (synthetic 14-day campaign, 12 probe devices),
a campaign data audit, a leakage-controlled AI early-warning model for uplink
degradation, and a two-page competition-style proposal. Part 2 is a separate
repository and is not included here.

**Final submission artifacts:**
[Report PDF](submission/TEMIX_Part1_Report.pdf) ·
[Report DOCX](submission/TEMIX_Part1_Report.docx) ·
[Proposal PDF](submission/TEMIX_Part1_Proposal.pdf) ·
[Proposal DOCX](submission/TEMIX_Part1_Proposal.docx) ·
[Slides PDF](submission/TEMIX_Part1_Slides.pdf) ·
[Slides PPTX](submission/TEMIX_Part1_Slides.pptx) ·
[`pqos_predictions.csv`](submission/pqos_predictions.csv)

---

## 1. Project overview

A container terminal in Vietnam wants to operate quay and yard cranes remotely
and to run automated guided vehicles (AGVs) between the quay and the yard.
Remote crane operation sends camera video upstream and control commands
downstream; AGVs add a hard stop-latency requirement. The assessment asks which
wireless technology should serve which machine, what the campaign evidence
supports, and what to do when the link degrades.

The supplied `Candidate_Package.zip` contains a synthetic 14-day measurement
campaign (12 probes: four quay cranes, four yard cranes and four AGVs; four
technology arms: LTE, 5G NSA, 5G SA and private Wi-Fi 6; 840 sessions and
329,524 measurement rows) plus 3,455 held-out prediction queries. This
repository contains the complete, reproducible Part 1 submission built from that
package:

- **Task 1 — data audit (20%):** campaign profile, data and campaign-design
  issues with evidence, likely cause and handling, and which technology
  comparisons are fair.
- **Task 2 — feasibility evidence (30%):** 12 device-type x technology cells
  assessed against the supplied requirements, failure locations and times,
  sample sufficiency for 99.9%/99.99% tail targets, and a recommendation per
  device type.
- **Task 3 — AI predictive QoS (25%):** probability that uplink falls below
  30 Mbps within the next 10 s or the link is lost, from the previous 60 s of
  history; leakage-controlled labels, event-level early-warning evaluation and
  false-alarm accounting.
- **Task 4 — competition-style proposal (15%):** two-page WIC-style proposal
  with Vietnamese context, users, architecture, fallback, safety, ethics and
  pilot KPIs.
- **Communication (10%):** explicit limitations, one-command reproducibility and
  independent verification.

---

## 2. Competition objectives and deliverable limits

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

**Final artifacts (`submission/`):**

| File | What it is | Limit check |
|---|---|---|
| [`TEMIX_Part1_Report.pdf`](submission/TEMIX_Part1_Report.pdf) | Tasks 1–3 + feasibility table, compiled from LaTeX | **5 pages** (limit 5) |
| [`TEMIX_Part1_Report.docx`](submission/TEMIX_Part1_Report.docx) | Same content, editable | - |
| [`TEMIX_Part1_Proposal.pdf`](submission/TEMIX_Part1_Proposal.pdf) | Task 4 two-page proposal | **2 pages** |
| [`TEMIX_Part1_Proposal.docx`](submission/TEMIX_Part1_Proposal.docx) | Same content, editable | - |
| [`TEMIX_Part1_Slides.pdf`](submission/TEMIX_Part1_Slides.pdf) | 10-minute presentation (Vietnamese) | **8 slides**, 16:9 |
| [`TEMIX_Part1_Slides.pptx`](submission/TEMIX_Part1_Slides.pptx) | Same narrative, editable PowerPoint rendition | 8 slides |
| [`pqos_predictions.csv`](submission/pqos_predictions.csv) | Official Task 3 prediction file, one row per query | 3,455 rows + header |

`pqos_predictions.csv` has header `query_id,p_drop`, is ordered as in
`source/Candidate_Package/Part1_5G_Smart_Port/pqos_queries.csv`, and is
byte-identical in `submission/` and `deliverables/`.

```
SHA-256  4e263826720f24fbeec6d2a7d8b5d3ce395d1fd59be68f33ccaa34ba6a116f39
```

The LaTeX sources are in `docs/latex/` (`TEMIX_Part1_Report.tex`,
`TEMIX_Part1_Proposal.tex`, `TEMIX_Part1_Slides.tex`). The architecture figure
`docs/assets/proposal_architecture.png` is drawn from `docs/latex/architecture.tex`
(the slides use the Vietnamese copy, `architecture_vi.tex`);
the charts in `outputs/part1_slides/` are drawn by `scripts/build_part1_slides.py`
from the committed Task 2 and Task 3 tables.

---

## 3. Main research contributions

1. **An auditable campaign assessment.** The pipeline profiles all 329,524 raw
   measurement rows, documents 22 data and design issues in
   `outputs/task1/data_issue_register.csv`, distinguishes fair from unfair
   technology comparisons at three support levels, and quantifies tail-evidence
   readiness rather than treating observed percentages as guarantees.
2. **A requirement-level feasibility matrix.** All 12 device-type x technology
   cells are assessed on time availability, RTT at the required percentile
   (inverse empirical CDF, no interpolation) and link losses, with denominator
   sensitivity (A/B/C), sample-sufficiency analysis and leave-one-unit-out
   robustness. Observed threshold attainment is kept distinct from SLA
   assurance.
3. **A leakage-controlled early-warning benchmark.** A locked L2 logistic
   regression on 278 trailing-window features is compared with prevalence,
   engineering-rule, balanced and tree-model baselines under chronological,
   session-grouped splits. Evaluation is event-level (episode detection and lead
   time) as well as anchor-level (PR-AUC, recall at fixed FPR), with explicit
   first-hit attribution and false-alarm clustering.
4. **A practical pilot proposal.** The two-page proposal translates the
   evidence into a per-machine connectivity split, a local safety fallback,
   accountability rules and measurable pilot KPIs.
5. **A verifiable release.** One command rebuilds every table, figure and the
   prediction CSV from the sealed archive; 41 unit tests and 38 submission
   checks verify the results and documents.

---

## 4. Methodology

**Data and provenance.** `Candidate_Package.zip` is the sealed input (SHA-256
`c57fa7762d14fa5eb26ec8067b4759f950c5844cf649f7bae8b3b6fb8b176396`); all 12
extracted members are byte-verified against the archive on every run. Raw
measurement timestamps are local UTC+7; analysis uses a UTC one-second grid
with session-aware keys. Exact duplicate session-second rows are collapsed to
one representative per session-second for analysis; conflicts and invalid
measurements are flagged rather than silently repaired. The audit records
exposure, missingness, schema failures, referential checks, join coverage and
sensitivity scenarios.

**Feasibility estimators.** Each cell is judged against the supplied
requirements: UL time availability at the device floor, RTT at the required
percentile, and link-loss experience. The strict UL denominator excludes the
disputed yard-crane R03 values above 500 Mbps (unit unresolved) and reports
as-recorded and scheduled-time bounds alongside. RTT quantiles use the inverse
empirical CDF. Tail assurance compares the nominal expected tail count with an
iid zero-failure reference and reports within-session dependence; every cell is
classified as insufficient for a 99.9%/99.99% guarantee. Comparisons are
reported at three pre-specified support levels (A/B/C) and checked with
leave-one-device/day/macro-out and weighting variants.

**Predictive QoS.** The supervised label is the observable part of the official
target: `UL < 30 Mbps` at any second in t+1…t+10 after a healthy anchor
(UL >= 40 Mbps over the previous 10 s with a complete 60 s history). The
link-loss component is not time-stamped in the campaign and is reported as
unresolved. Each anchor has 278 trailing-window features in five groups (UL/DL
level, UL/DL change, SINR/RSRP, latency/loss, location/serving context).
Daily blocks are strictly chronological and sessions keep one role: fit 5–9 Oct
(20,390 labels), calibration 10 Oct, operating day 11 Oct for threshold
selection, temporal evaluation 12–14 Oct (14,407 labelled anchors, 790
positives, 5.48% prevalence). The 267 held-out sessions (3,455 queries) were
quarantined and opened only after model, calibrator and threshold were locked.
Model candidates are prevalence (M0), three-feature engineering rules (M1), L2
logistic regression (M2, plus a balanced variant), LightGBM (M3) and XGBoost
(M4); the locked choice is M2. Verification is by `scripts/verify_task3.py`
(independent re-derivation of 14,618 timestamp-aligned anchors and 147 rolling
feature windows) and `scripts/verify_submission.py` (38 checks).

**Historical tuning record.** A supplementary Optuna sweep (300 trials: 186
completed, 114 pruned, 0 failed; M4 147/93, M3 22/18, M2 17/3) is summarised in
`outputs/task3_optimization/` (`OPTIMIZATION_SUMMARY.md`,
`model_comparison.csv`, `seed_summary.csv`, `best_params.json`). It was not
adopted: the locked model, calibration and threshold are unchanged. Raw trial
tables, seed results and the Colab checkpoint archive are excluded as large
binary intermediates.

---

## 5. Principal empirical findings

**Data audit.** 840 sessions (538 completed, 35 aborted, 267 held out),
329,524 raw measurement rows, 328,540 distinct session-seconds (984 duplicate
rows), 3,455 official queries, 0 conflicting keys, 24,827 negative
one-way-delay rows and 22,872 suspect uplink rows flagged. 12 probe devices;
2 macro sites and 8 Wi-Fi 6 APs. All campaign data are synthetic.

**Feasibility (12 device-type x technology cells).** Two of twelve cells met
both observed service thresholds: quay-crane Wi-Fi 6 (**99.86%** uplink
availability, **40.0 ms** at P99.9) and yard-crane 5G SA (**99.98%**,
**45.0 ms** at P99.9). Quay-crane 5G SA reached 83.44% uplink availability at
60.4 ms and fails the UL floor; every AGV cell misses the 30 ms P99.99 bound,
the best being 5G SA at 182.3 ms. No cell has enough independent tail exposure
to verify a 99.9% or 99.99% guarantee, so these are pilot candidates, not SLA
evidence.

**Predictive QoS.** Locked model M2 (logistic regression, full feature group,
raw calibration) over 278 features. Average precision **0.300** on the
held-out three-day block versus **0.072** for the engineering-rule baseline M1
(0.053 for the trivial base rate M0). At a common 4.99% false-positive rate,
recall is **35.19%** versus **8.10%** for M1. At the locked operating
threshold, recall is **37.72%** at an actual FPR of **6.10%** (M1: 7.34% at
4.08%). Positive labels: 2,314 anchors in 316 episodes over 39,945 negatives
and 662 unresolved, 42,921 healthy anchors of 74,628 complete-history seconds.
Event attribution: 477 episodes with observed onset, **133** with at least one
eligible anchor in the prior 10 s; under first-hit attribution **103** of those
have an assigned opportunity and **81** have an opportunity at exactly 10 s;
50 detected, 29 timely (6.08%), 53 missed with an assigned opportunity, 344
with no eligible anchor. False alarms: 830 one-second alarms in 253 clusters
over 4.0 labelled session-hours (63.2 clusters/hour).

The authoritative numbers are in `outputs/part1_report/facts.json` and
`outputs/task3/event_metric_reconciliation.csv`.

---

## 6. Practical implications

- **Pilot connectivity split:** private Wi-Fi 6 as the primary candidate for
  quay cranes (with a separate 5G SA path to be tested), conditional 5G SA for
  yard cranes, and onboard control plus supervised wireless for AGVs, whose
  latency tail misses the 30 ms P99.99 bound in every measured cell.
- **Safety must be local and network-independent:** interlocks, safe hold and
  onboard stop are required; the fallback plan pauses or holds the machine
  locally and resumes only through supervised handback. Operators keep stop
  authority; OEMs define safe states; an independent assessor validates them;
  the port safety lead signs off before expansion.
- **pQoS is a shadow-mode supplement, not a motion authority.** The 10-second
  timestamp lead leaves no measured margin for sensing, scoring, transmission
  or actuation; probabilities are not calibrated for automatic action, and any
  future operator advisory needs an agreed alarm budget.
- **Data collection before scale:** resolve the yard-crane uplink unit
  question, add synchronised loss/recovery/heartbeat logs, retain per-AP
  identity, and repeat measurements across devices, routes, shifts and days to
  accumulate independent tail exposure. Private 5G, edge breakout, extra cells
  and operator QoS remain pilot hypotheses, not measured results.

---

## 7. Scientific limitations and assumptions

**Assumptions.**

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
- UL values above the 500 Mbps audit screen are unresolved in unit; they are
  excluded from the strict denominator, not converted.
- Capacity and feasibility statements are bounded by the campaign's sample
  size; 99.9%/99.99% targets are reported with the sample sufficiency
  analysis, not as guarantees.
- The Task 3 run reflects the campaign's device and NR_SA condition; the
  official queries belong to sessions with hidden end times, so the target on
  the official queries cannot be observed.

**Limitations.**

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

---

## 8. Repository structure

```
configs/             project, task1, task2, eda, task3 YAML configuration
scripts/             run_task1.py, run_task2.py, run_eda.py, run_task3.py,
                     reproduce.py (the single reproduction entry point),
                     verify_task3.py, verify_submission.py,
                     build_latex_docs.py, build_part1_report.py,
                     build_part1_slides.py, style_docx.py
src/                 analysis modules: task1_*, task2_*, eda_*,
                     task3_data, task3_pipeline, task3_eval, task3_models,
                     task3_reporting
tests/               unittest suite (41 tests), including published-value pins
outputs/             generated tables, figures, facts registry and per-stage
                     artifact manifests (task1, task2, eda, task3,
                     part1_report, part1_slides, task3_optimization)
reports/             generated HTML/PDF/XLSX reports for EDA and Task 3
docs/                method and decision documents (TASK1..TASK3, data
                     dictionary, environment report, reuse ledgers),
                     requirements traceability matrix, LaTeX sources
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

## 9. Installation, reproduction and verification

Verified with **CPython 3.13.5 on Windows x64**; the analysis code uses
standard cross-platform libraries and repository-relative paths.

Pinned dependencies are declared in three chained files:

- `requirements-task2.txt` — numpy 2.2.6, pandas 3.0.1, pyarrow 23.0.1,
  scipy 1.16.1, matplotlib 3.10.5, PyYAML 6.0.2, Pillow 11.3.0, ...
- `requirements-eda.txt` — adds `openpyxl 3.1.5`, `pypdf 6.14.2`
- `requirements-task3.txt` — adds `joblib 1.5.2`, `scikit-learn 1.8.0`,
  `lightgbm 4.6.0`, `xgboost 3.2.0`

The one-step install is either of:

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
`xelatex` (TeX Live/MiKTeX), `pandoc`, and the Python packages
`python-docx`, `python-pptx`, `openpyxl`, `pypdf`, `pymupdf`.
`scripts/verify_submission.py` needs `pymupdf`, `pypdf` and `python-docx`.
See `docs/ENVIRONMENT_REPORT.md` and `docs/TASK3_EXECUTION_ENVIRONMENT.md`
for the runtime record and `requirements-task3.txt` for the pinned chain.

### Reproduction command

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

Optional document rebuild (requires xelatex, pandoc, python-docx,
python-pptx; Chrome/Edge for the HTML report preview):

```
python -B scripts/build_part1_slides.py    # charts and PPTX (the report uses one chart)
python -B scripts/build_latex_docs.py report proposal slides
python -B scripts/build_part1_report.py
```

The LaTeX sources are the single source of truth for the submission report,
proposal and slide PDFs; `build_part1_slides.py` builds the editable PPTX and
`build_part1_report.py` refreshes the HTML companion report, `facts.json` and a
preview PDF in `outputs/part1_report/` (it does not touch `submission/`).

Latest verified state of this repository, from a clean clone:

- `scripts/reproduce.py --all` → completed, prediction CSV SHA-256 unchanged
- `scripts/verify_task3.py` → passed (185 existing paths, 14,618 anchors, 147 rolling-feature windows)
- `scripts/verify_submission.py` → **38/38** checks passed
- `unittest discover` → **41 tests OK**

---

## 10. Data provenance and integrity

- `Candidate_Package.zip` (8,733,752 B) is the sealed input. Its SHA-256 is
  `c57fa7762d14fa5eb26ec8067b4759f950c5844cf649f7bae8b3b6fb8b176396`.
  All 12 extracted members are byte-verified against the archive on every run.
- The package README states that **all Part 1 data are synthetic**; the
  package contains no separate licence or confidentiality notice. The archive
  and its extracted members are retained verbatim so the full pipeline can be
  reproduced and independently verified. No other external dataset is included.
- The zip is stored unmodified; `.gitattributes` sets `* -text` so Git applies
  no end-of-line conversion to any file. Candidate data line endings (mixed
  CRLF/LF) are preserved exactly.
- Every generated table and figure is recorded with size and SHA-256 in the
  stage manifests (`outputs/task1|task2|eda|task3/artifact_manifest.csv`).
- The locked model and predictions were not retrained or altered:
  `deliverables/pqos_predictions.csv` has SHA-256
  `4e263826720f24fbeec6d2a7d8b5d3ce395d1fd59be68f33ccaa34ba6a116f39`, and the
  model lock hash is
  `14b47191356b54e9be440e86709f42406555db24a8fdd696d482d1e8cb8b3c73`.

---

## 11. References and acknowledgements

The synthetic candidate package supplied for the TEMIX technical assessment is
used as received. The report cites the following sources:

1. Candidate package, `Part 1 README_CANDIDATE.md`, `PRIMER.md` and
   `requirements.csv` (supplied assessment materials, 2026).
2. ITU-R, *Minimum requirements related to technical performance for IMT-2020
   radio interface(s)*, Report M.2410-0, 2017.
3. 3GPP, *TS 23.288 — Architecture enhancements for 5G System to support
   network data analytics services (NWDAF)*, Release 18.
4. ETSI, *GS MEC 003 — Multi-access Edge Computing: Framework and Reference
   Architecture*, V4.1.1, 2025.
5. ISO 13849-1:2023, *Safety of machinery — Safety-related parts of control
   systems — Part 1: General principles for design*.
6. ISO 3691-4:2023, *Industrial trucks — Safety requirements and verification —
   Part 4: Driverless industrial trucks and their systems*.

---

## 12. AI Use Declaration

OpenAI Codex and Hermes Agent (DeepSeek) assisted with code implementation,
debugging, refactoring and documentation. Anthropic Claude Code assisted with
the consistency audit, rewriting and language revision, translation of the
presentation into Vietnamese, figure preparation and document layout.

The author directed the problem formulation, methods, experimental design,
analysis and conclusions, reviewed and tested the AI-assisted work, and takes
full responsibility for it.

Tools and verification: OpenAI Codex (analysis code and report drafting),
Hermes Agent / DeepSeek (reproduction runner, repository packaging, document
and slide preparation) and Claude Code (consistency audit, rewriting for
concision, Vietnamese translation of the slides and speaker notes, figures and
layout). The reported results were checked against the audited outputs by the
committed verification suite (`scripts/verify_task3.py`,
`scripts/verify_submission.py`, 41 automated tests).
