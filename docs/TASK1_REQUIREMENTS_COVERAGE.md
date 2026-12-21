# Task 1 requirements coverage

The official source lines are linked from the [requirements traceability matrix](REQUIREMENTS_TRACEABILITY_MATRIX.csv). The artifacts below support the consolidated Part 1 report in `submission/`.

| Official requirement | Delivered evidence | Status |
|---|---|---|
| P20, campaign scope and volume | [Inventory](../outputs/task1/data_inventory.csv), [coverage](../outputs/task1/campaign_coverage.csv), [sessions](../outputs/task1/session_integrity.csv) and [audit report](TASK1_DATA_AUDIT_REPORT.md). | Covered |
| P21, issues with evidence, likely cause and handling | [Issue register](../outputs/task1/data_issue_register.csv), [measurement diagnostics](../outputs/task1/measurement_quality.csv) and [downstream data policy](TASK1_DOWNSTREAM_DATA_POLICY.md). | Covered. Hypotheses remain labelled. |
| P22, explain fair and unfair technology comparisons | Three comparison levels, [per-stratum overlap](../outputs/task1/common_support.csv), [classification matrix](../outputs/task1/comparability_matrix.csv) and locked context rule. | Covered. Weak and unsupported strata are explicit. |
| P13–P14, timezone and data/design impact | [Temporal checks](../outputs/task1/temporal_integrity.csv), [joins](../outputs/task1/join_audit.csv), [schema](../outputs/task1/schema_validation.csv), [referential findings](../outputs/task1/referential_integrity.csv) and timezone/denominator policy. | Covered. Inferred timezone and provenance limits remain visible. |
| P50, explainability and reproducibility for the Task 1 contribution | [Manifest](../outputs/task1/artifact_manifest.csv), Task 1 runner, unit tests and [README](../README.md). | Covered; `scripts/reproduce.py --all` regenerates every table, figure and `pqos_predictions.csv`. |
| Task 2 and 3 data readiness | [Purpose-specific quality gates](../outputs/task1/quality_gate_results.csv), [tail evidence](../outputs/task1/tail_evidence_readiness.csv), [audited measurements](../data/audited/audited_measurements.parquet), [session layer](../data/audited/audited_sessions.parquet), [eligibility layer](../data/audited/analysis_eligibility.parquet) and [reuse ledger](TASK1_LEGACY_REUSE_LEDGER.md). | Covered; Task 2 and Task 3 build on this audited layer. |

The audit generates the requested Parquet and CSV files with five diagnostic figures. Missingness is shown through per-technology field counts and a figure focused on confirmed validity flags. Source contracts, eligibility flags and issue treatments preserve the raw values needed for reliability analysis.
