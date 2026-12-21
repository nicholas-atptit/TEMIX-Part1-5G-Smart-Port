# Task 1 data audit report

**Task 1 audit.** This audit profiles the synthetic campaign, records issues and classifies the comparisons that its design supports. Task 2 and Task 3 build on this audited layer under their own eligibility, comparison and validation rules.

## Campaign profile

The measurement file contains **329,524 rows** and **328,540 distinct linked session-seconds** from 12 devices in 4 technology arms, from 2026-10-05 00:13:14 to 2026-10-18 22:52:49 local time (UTC+7). There are **840 sessions**, including 538 completed, 35 aborted and 267 held out. Measurements cover 573 of 573 non-held-out sessions. Profile tables cover device, site label, region, date, six-hour band, ship proxy, mobility proxy and session status. Held-out histories are scoped to inference. [Inventory](../outputs/task1/data_inventory.csv) · [Coverage](../outputs/task1/campaign_coverage.csv) · [Session evidence](../outputs/task1/session_integrity.csv)

## Observed measurement and design findings

- **Repeated records.** 984 extra exact copies and 0 conflicting key rows. Only one representative is eligible per identical session-second. The canonical table retains all source records. 7,538 session-second rows coincide on device/time across sessions, including 4,396 in same-technology coincidences. Distinct session IDs remain intact. [Referential integrity](../outputs/task1/referential_integrity.csv) · [Temporal integrity](../outputs/task1/temporal_integrity.csv)
- **KPI validity.** 24,827 negative one-way delays are physically invalid. 22,872 UL rows exceed the 500 Mbps audit screen, including 22,872 whole-number values. Possible mixed units remain unconfirmed. 1,609 zero UL records remain observations with an ambiguous outage interpretation. Positive high RTT is retained. [Measurement quality](../outputs/task1/measurement_quality.csv)
- **Location and site identity.** 1,325 origin rows are flagged and removed only from context-based denominators. 66,201 Wi-Fi rows use a generic AP label. Per-AP handover and serving-site matches are unsupported. Berth presence is a UTC interval and quay-span proxy. [Join audit](../outputs/task1/join_audit.csv) · [Coverage](../outputs/task1/campaign_coverage.csv)
- **Abort and missingness.** Observed aborted/non-held-out counts are LTE 2/110/NR_NSA 7/80/NR_SA 26/273/WIFI6 0/110. Abort events occurred on 1 device type (quay_crane). The recorded half-open windows contain 0 unobserved seconds after key reconciliation. Under the nominal 600-second plan, **15,260 further seconds** are unobserved after abort. These sessions supplied 5,740 recorded seconds before the endpoint. Their last recorded samples include 0 zero-UL readings and 0 full-packet-loss readings. The session status supplies evidence of link loss and the exact outage timing remains unknown. [Session evidence](../outputs/task1/session_integrity.csv) · [Imbalance](../outputs/task1/campaign_imbalance.csv)
- **Held-out queries.** 3,455 queries and 207,300 history rows are supplied across 249 held-out sessions. 3,455 queries across 249 sessions meet the audited input contract. 376 recorded campaign session-seconds intersect exact held-out device times, with 0 on the same technology. The conservative guard covers 489 campaign session-seconds. The NR_SA quay-crane development population has 83,640 sample-eligible seconds before anchor and label construction, with 0 UL magnitude flags and 0 negative OWD flags in that population. [Temporal integrity](../outputs/task1/temporal_integrity.csv) · [Eligibility layer](../data/audited/analysis_eligibility.parquet)

The issue register separates observations from possible causes and gives row and session counts, units of analysis, treatments and downstream consequences. [Issue register](../outputs/task1/data_issue_register.csv)

## Comparability and tail evidence

Level A permits observed-campaign descriptions across all 18 device-type/pair combinations. Level B has 18/18 conditional contrasts in coarse shared shift/zone/ship strata. Level C applies the same-device, same-local-date and 300 m along-quay criteria. Its results are **CONDITIONALLY_COMPARABLE 5, INSUFFICIENT_EVIDENCE 12, NOT_COMPARABLE 1**. Campaign scheduling, simultaneous sessions, unmeasured network load and probe configuration prevent causal interpretation. Matched strata describe only retained exposure. [Comparison matrix](../outputs/task1/comparability_matrix.csv) · [Per-stratum support](../outputs/task1/common_support.csv)

Fine comparisons without adequate support include:

- agv LTE / NR_NSA: INSUFFICIENT_EVIDENCE, 5.1% and 9.0% retained.
- agv LTE / NR_SA: INSUFFICIENT_EVIDENCE, 17.1% and 8.2% retained.
- agv NR_NSA / NR_SA: INSUFFICIENT_EVIDENCE, 9.5% and 6.2% retained.
- quay_crane LTE / NR_NSA: INSUFFICIENT_EVIDENCE, 9.9% and 21.1% retained.
- quay_crane LTE / WIFI6: INSUFFICIENT_EVIDENCE, 6.9% and 14.8% retained.
- quay_crane NR_NSA / NR_SA: INSUFFICIENT_EVIDENCE, 32.8% and 9.3% retained.
- quay_crane NR_SA / WIFI6: INSUFFICIENT_EVIDENCE, 9.6% and 33.2% retained.
- yard_crane LTE / NR_NSA: INSUFFICIENT_EVIDENCE, 4.0% and 1.8% retained.
- yard_crane LTE / NR_SA: INSUFFICIENT_EVIDENCE, 4.0% and 1.7% retained.
- yard_crane LTE / WIFI6: NOT_COMPARABLE, 0.0% and 0.0% retained.
- yard_crane NR_NSA / NR_SA: INSUFFICIENT_EVIDENCE, 6.6% and 0.9% retained.
- yard_crane NR_NSA / WIFI6: INSUFFICIENT_EVIDENCE, 3.1% and 0.2% retained.
- yard_crane NR_SA / WIFI6: INSUFFICIENT_EVIDENCE, 3.9% and 8.1% retained.

Nominal expected observations above the requested RTT percentiles range from **1.26 to 83.64 per cell**, with only 1.26–3.84 at the AGV 99.99th percentile. Cells have 21–158 sessions containing admissible RTT. Pooled, within-session centered lag-1 correlations range from 0.00 to 0.39. Overlapping exposure and termination limit effective sample size. Resampling cannot produce evidence of an unobserved rare event. [Tail evidence readiness](../outputs/task1/tail_evidence_readiness.csv)

## Gates and handoff

The audit produced 22 issue entries and 14 purpose-specific results across G1–G10. Source integrity and reproducibility checks pass. Fine comparisons outside support and extreme-tail assurance remain unresolved. The data layer supports Task 2 with explicit eligibility, comparison and denominator policies and Task 3 with leakage-controlled labels and chronological validation. [Gates](../outputs/task1/quality_gate_results.csv) · [Downstream policy](TASK1_DOWNSTREAM_DATA_POLICY.md)

## Audit figures

[Device and technology](../outputs/task1/figures/device_technology_coverage.png) · [Temporal and spatial coverage](../outputs/task1/figures/temporal_spatial_coverage.png) · [Session terminations](../outputs/task1/figures/session_termination.png) · [KPI validity](../outputs/task1/figures/measurement_validity_by_technology.png) · [Common support](../outputs/task1/figures/common_support.png)

The reproduction command and independent checks are documented in the [repository README](../README.md).
