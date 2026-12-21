# Task 3 — Legacy reuse ledger

| Status | Prior source (read-only, not redistributed) | Local use and verification |
|---|---|---|
| REUSED | `research_executor/audit/hashes.py`, streaming SHA-256 | Reuse the verified primitive in `src/task1_data.py`. Compare the full protected manifest before and after Task 3 and independently check every published file's size and digest. |
| REUSED | `src/eda_events.py`, `development_traces` and `complete_anchors` | Reuse locked contiguous traces, official UL guards and abort accounting. Independently recompute targets by list slicing and reconcile all seven EDA reference counts. |
| ADAPTED | `prior-work/VSEF/pit-h5/h5_core.py` and `prior-work/VSEF/financial_ml_transferability/evaluation/splits.py` | Adapt cutoff, maturity and purge concepts. Replace trading dates, ticker and finance targets with intact sessions and complete time footprints. Automated cross-role tests inspect timestamps and IDs. |
| ADAPTED CONCEPT | `prior-work/RAIDS/statistics.py` | Preserve within-session structure in descriptive group perturbation and treat dates with overlapping device exposures as dependence blocks. Three evaluation dates do not support precise block intervals. |
| REUSED | `src/eda_report.py` | Reuse the offline HTML renderer, with local PNG embedding. Task 3 PDF layout renders the same analytical content. |
| REFERENCE ONLY | Legacy finance rolling features and probability protocols (private prior work, not included) | Feature implementation here uses exact trailing seconds and the same encoder for 60-row official histories. No finance indicators, trading calendar, market-level calibration or legacy runtime imports. |

Prior-work repositories were accessed read-only during discovery. Task 3 needs only the workspace and pinned package versions.
