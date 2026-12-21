# Task 2 connectivity feasibility

**2 of 12 cells meet both observed thresholds.** Quay-crane Wi-Fi 6 recorded 99.864% UL availability and 40.0 ms P99.9. Yard-crane 5G SA recorded 99.979% strict UL availability and 45.0 ms P99.9. Its scheduled UL bounds are 78.415–99.984%, so that finding remains conditional. All AGV arms miss P99.99 ≤30 ms. Statistical assurance remains insufficient in every cell. [Decision matrix](../outputs/task2/feasibility_matrix.csv)

## Observed threshold results

| Device | Technology | UL availability and outcome | Required RTT percentile and outcome | Aborted / sessions | Decision |
|---|---|---:|---:|---:|---|
| AGV | LTE | 99.966% PASS | 273.0 ms FAIL | 0/39 | DOES_NOT_MEET_EMPIRICAL_REQUIREMENT |
| AGV | 5G NSA | 99.929% PASS | 263.1 ms FAIL | 0/21 | DOES_NOT_MEET_EMPIRICAL_REQUIREMENT |
| AGV | 5G SA | 100.000% PASS | 182.3 ms FAIL | 0/64 | DOES_NOT_MEET_EMPIRICAL_REQUIREMENT |
| AGV | Wi-Fi 6 | 94.326% FAIL | 619.3 ms FAIL | 0/46 | DOES_NOT_MEET_EMPIRICAL_REQUIREMENT |
| Quay crane | LTE | 3.555% FAIL | 209.3 ms FAIL | 2/46 | DOES_NOT_MEET_EMPIRICAL_REQUIREMENT |
| Quay crane | 5G NSA | 13.958% FAIL | 183.6 ms FAIL | 7/29 | DOES_NOT_MEET_EMPIRICAL_REQUIREMENT |
| Quay crane | 5G SA | 83.439% FAIL | 60.4 ms FAIL | 26/158 | DOES_NOT_MEET_EMPIRICAL_REQUIREMENT |
| Quay crane | Wi-Fi 6 | 99.864% PASS | 40.0 ms PASS | 0/27 | MEETS_EMPIRICAL_REQUIREMENT |
| Yard crane | LTE | 91.385% FAIL | 209.8 ms FAIL | 0/25 | CONDITIONAL |
| Yard crane | 5G NSA | 89.140% FAIL | 140.6 ms FAIL | 0/30 | CONDITIONAL |
| Yard crane | 5G SA | 99.979% PASS | 45.0 ms PASS | 0/51 | CONDITIONAL |
| Yard crane | Wi-Fi 6 | 99.695% PASS | 239.6 ms FAIL | 0/37 | CONDITIONAL |

[Decision matrix](../outputs/task2/feasibility_matrix.csv) · [RTT detail](../outputs/task2/latency_percentiles.csv) · [KPI profiles](../outputs/task2/kpi_summary.csv)

## Units, loss and dependence

- The official UL label is Mbps. The unit issue remains open in 4 yard-crane cells. The strict analysis excludes 22,790 distinct disputed session-seconds from the primary UL denominator while retaining their other eligible metrics. Strict versus as-recorded observed UL leaves 0 changed UL PASS/FAIL decisions. Source records and values are preserved. [Denominator scenarios](../outputs/task2/denominator_sensitivity.csv)
- 7,538 overlap rows represent 3,769 coincident device-time groups and 34 distinct sessions. All 2,198 same-technology coincident groups have different KPI or positional payloads. Distinct session IDs and different payloads rule out ordinary exact copies. The source does not resolve whether the coincident tests were intended to occur concurrently. [Overlap sensitivity](../outputs/task2/robustness_results.csv) · [Task 1 temporal evidence](../outputs/task1/temporal_integrity.csv)
- All 35 aborts occur in quay-crane sessions. Their 15,260 nominal post-abort seconds remain unobserved. For quay-crane 5G SA, UL availability changes from 83.439% observed to 73.616% in scenario C. All three affected cellular arms have an infinite modelled P99.9 in C because failure opportunities outnumber the admissible tail. The discrete B marker is an analytical sensitivity. [Session reliability](../outputs/task2/session_reliability.csv) · [Denominator scenarios](../outputs/task2/denominator_sensitivity.csv)
- Nominal expected upper-tail counts at AGV P99.99 range from 1.26 to 3.84. As iid-only zero-failure references, P99.9 and P99.99 would require 2,995 and 29,956 genuinely independent opportunities, respectively. Current session and date counts provide exposure descriptions. Extend a stratified pilot over more independent device-route-day exposures, log link failures and exact timing, and verify latency under production-like load before assurance. [Tail evidence](../outputs/task2/tail_assurance.csv)

## Fair comparisons and robustness

Fine common support retains 5 device-type/pair contrasts, with 10 effect estimates across UL and RTT. For quay-crane LTE minus 5G SA, the standardized UL difference is -83.42 pp on coarse support and -85.61 pp on fine support. These contrasts describe different populations. Yard-crane LTE versus Wi-Fi 6 has zero fine shared strata. The Task 1 comparison rule is unchanged. Intervals were withheld for 10 fine estimates because shared dates or valid block draws were too sparse. [Technology comparisons](../outputs/task2/technology_comparisons.csv) · [Stratum effects](../outputs/task2/common_support_effects.csv)

The four denominator rows per cell yield 0 threshold-classification changes versus the strict observed reference. Across weighting, omission and quantile checks, 1 variant rows change UL classification and 0 change RTT classification. Yard-crane Wi-Fi 6 UL drops from 99.695% with observed-second weighting to 79.811% when giving each session equal weight, including sparsely eligible sessions. [Robustness](../outputs/task2/robustness_results.csv) · [Denominator scenarios](../outputs/task2/denominator_sensitivity.csv)

## Where and when degradation was observed

Quay-crane 5G SA UL misses are 35.65% across 34,897 seconds inside the berth proxy and 2.83% across 48,395 seconds outside it. RTT >50 ms occurs in 1.30% and 0.05% of those intervals. The 06:00–11:59 local band has 24.38% UL misses compared with 2.06% at 00:00–05:59. Berth geometry, operating schedule and radio conditions are plausible explanations. No directly measured obstruction or congestion is available. Macro distance, RSRP/SINR bands, serving changes and mobility proxies support additional stratification. Wi-Fi AP-level attribution remains unavailable. [Spatial diagnostics](../outputs/task2/spatial_diagnostics.csv) · [Operational diagnostics](../outputs/task2/operational_diagnostics.csv)

For yard-crane 5G SA, RTT >50 ms occurs in 0.011% of eligible seconds within 250 m of a recorded macro and 0.034% at 250–499 m. These rates reflect very few events. AGV 5G SA RTT >30 ms occurs in 27.63% of the 18:00–23:59 band and 0.07% at 00:00–05:59. The campaign cannot isolate load, mobility or coverage effects from scheduling. [Spatial diagnostics](../outputs/task2/spatial_diagnostics.csv) · [Operational diagnostics](../outputs/task2/operational_diagnostics.csv)

## Device-specific recommendations

- **Quay crane.** Pilot private Wi-Fi 6 on the measured crane corridor, with a locally enforced safe pause on link degradation. Instrument AP identity and roaming, verify interference and concurrent camera load, map redundant coverage, and test fail-safe state and handoff at berth extremes.
- **Yard crane.** Use 5G SA as a conditional pilot candidate after verifying disputed uplink values and all scheduled exposure. Recollect UL with calibrated units across stack geometries, confirm operator QoS and coverage commitments, and measure whether additional cells or edge compute address the observed bottleneck.
- **AGV.** Keep time-critical control local and use wireless for supervised traffic until a new route trial verifies P99.99 and fail-safe operation. Collect independent route traversals under motion and load, instrument failover and latency budgets, and validate local stop/recovery with the equipment owner.

[Recommendation evidence and assumptions](../outputs/task2/recommendation_matrix.csv)

## Handoff and figures

Task 3 uses Task 1's unchanged development eligibility and maintains held-out isolation. Task 2 results inform diagnostic covariates under strict as-of treatment; the Task 4 proposal in `submission/` distinguishes empirical screening from field validation and keeps fallback independent of unverified network guarantees.

[Feasibility grid](../outputs/task2/figures/feasibility_matrix.png) · [UL distributions](../outputs/task2/figures/uplink_distributions.png) · [RTT tails](../outputs/task2/figures/rtt_tail_ccdf.png) · [Availability sensitivity](../outputs/task2/figures/availability_and_abort_sensitivity.png) · [Fine comparisons](../outputs/task2/figures/fine_common_support_effects.png) · [Berth context](../outputs/task2/figures/quay_berth_context.png)

[Methodology](TASK2_STATISTICAL_METHODOLOGY.md) · [Limitations](TASK2_LIMITATIONS.md) · [README](../README.md)
