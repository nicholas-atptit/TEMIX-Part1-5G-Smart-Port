# Task 2 statistical methodology

## Official requirements

Task 2 asks whether each device type and technology meets time availability and the required RTT percentile, accounting for link losses. It also asks where and when problems occur, how strong the evidence is and what to recommend for each device type. The official submission requires a feasibility table in the Part 1 report. Task 2 does not prescribe a figure type, inference procedure or comparison split. [Task 2 brief](../source/Candidate_Package/Part1_5G_Smart_Port/README_CANDIDATE.md#task-2-feasibility-evidence-30-) · [Service thresholds](../source/Candidate_Package/Part1_5G_Smart_Port/requirements.csv) · [Primer](../source/Candidate_Package/Part1_5G_Smart_Port/PRIMER.md)

| Device type | UL floor and required availability | RTT threshold and percentile |
|---|---|---|
| Quay crane | ≥30 Mbps for ≥99.0% of eligible time | P99.9 ≤50 ms |
| Yard crane | ≥20 Mbps for ≥99.0% of eligible time | P99.9 ≤50 ms |
| AGV | ≥2 Mbps for ≥99.9% of eligible time | P99.99 ≤30 ms |

## Population, thresholds and missingness

The primary estimand weights each linked, non-held-out session-second equally. Four devices per type form a fixed tested cohort. Task 1 flags preserve the distinctions between source rows, non-conflicting sample records, role-specific KPI validity and roster time. Held-out sessions, queries and histories remain reserved for Task 3. Their end times and outcomes are unavailable in the roster. The main calculation never opens the held-out histories for evaluation. The recorded session duration is its half-open interval. Simultaneous observations from distinct sessions remain distinct in the primary calculation. Same-device and same-technology inverse-multiplicity weighting is a sensitivity.

UL availability is the percentage of eligible session-seconds at or above the device's minimum. RTT uses positive finite observations and the percentage of eligible seconds at or below its threshold. The required percentile uses the inverse empirical CDF, with integer rank ceil(p × n). The threshold count and quantile therefore give the same empirical classification under the brief's inclusive threshold interpretation. Linear interpolation is a sensitivity. High positive RTT, low throughput and high packet loss are retained. Negative OWD is physically invalid and is never substituted for RTT.

The 500 Mbps screen is inherited from Task 1. The official README and source column specify Mbps. The archive supplies no calibration metadata or alternate unit map. A plausible explanation is session-specific units or scaling, and generator changes are another possibility. High positive values remain exactly as recorded. Strict observed, as-recorded observed and scheduled-time bounds quantify their influence. Disputed seconds stay unknown in strict bounds. Each affected cell receives a conditional final judgment even if both observed decisions agree.

## Denominator policies

| Policy | Estimand |
|---|---|
| A observed-only | Strict UL uses the locked throughput mask. As-recorded UL additionally admits finite, nonnegative disputed magnitudes. RTT uses its own observed validity flag. |
| B confirmed failure-aware | Add one virtual failed probe opportunity per documented aborted roster session at its excluded boundary. This marker is a discrete convention using the one-second opportunity unit. It makes no estimate of exact onset or duration. Confirmed link-loss events are separately counted per session. RTT markers sort as +∞. |
| C conservative nominal-time scenario | Treat nominal post-abort opportunities as unavailable. Keep screened UL and unrelated missing recorded observations unknown in the C denominator. A positive infinity RTT quantile in this scenario represents that analytical convention. |
| Scheduled identification bounds | Use the nominal scheduled grid. Remaining unknown opportunities can all meet or all miss each threshold. Best and worst endpoints are calculated separately for each policy and do not add physical records. |

Session completion and confirmed terminations use the non-held-out roster denominator. Equal-session weighting averages threshold rates across sessions and remains a separate estimand.

## Comparison and uncertainty

- A is an unadjusted difference over each arm's recorded population. B and C use the existing Task 1 coarse and fine keys and classifications. Task 2 verifies arm counts against the locked strata and checks KPI-filtered exposure against the same minimum rule. That rule requires two shared strata, three sessions and two dates per arm and at least 10% of each arm's eligible observations retained. Report additional metric-specific exclusion without upgrading a Task 1 classification. Report standardized UL availability and RTT exceedance differences with common fixed weights proportional to pooled structural exposure of each stratum. Throughput, signal, RTT and termination are absent from the eligibility strata.
- Circular local-calendar blocks of two days preserve all devices, technologies, sessions and simultaneous exposures on each resampled date. Both arms use the same date draws. The complete campaign calendar includes time with no observations in a given arm. The seed is 20261210 and the budget is 1,000 draws. Intervals are central 95% percentiles conditional on the tested device cohort. One- and three-day blocks are sensitivities. Withhold absolute intervals below eight observed dates or 90% valid draws. Contrast intervals require eight dates with both arms and 90% of draws with both arms in every fixed stratum. Degenerate intervals are withheld.
- Only seven non-overlapping two-day calendar blocks fit in 14 dates. Exchangeability or independence of those blocks and generalization to new devices remain unverified. Session and device counts are exposure-cluster counts. One-sided 95% exact binomial upper limits are hypothetical iid references. With zero failures, ceil(log(0.05)/log(1−q)) independent opportunities are required to bound exceedance probability at q. Resampling cannot provide evidence of unobserved rare events. No hypothesis tests are run.
- Focused sensitivity checks vary denominator policies, disputed UL inclusion, session weighting, coincident-session weighting, leaving a device, day or macro out, quantile interpolation and block length. Locked coarse and fine comparisons preserve distinct target populations.

## Decision rule declared before final matrix

Use empirical PASS or FAIL for each observed strict threshold independently. A joint pass requires both. Missing eligible samples produce INSUFFICIENT_EVIDENCE. Unresolved high-magnitude UL produces a CONDITIONAL judgment while preserving underlying empirical PASS/FAIL. Otherwise use MEETS_EMPIRICAL_REQUIREMENT or DOES_NOT_MEET_EMPIRICAL_REQUIREMENT. Statistical assurance is insufficient when the required independent exposure and coverage remain unverified. Operational recommendations independently consider scenario bounds, geometry, cohort limitations and loss exposure.

Ship exposure is a schedule-and-geometry proxy. Cell distance is horizontal distance to the recorded macro. Wi-Fi AP remains unresolved. Reported serving-ID changes and adjacent position changes are proxies. Session-end diagnostics use the last observed record, with exact onset unknown. Radio load, actual obstruction, AP transitions, multi-path failover and end-to-end application control time remain unmeasured. [Task 1 policy](TASK1_DOWNSTREAM_DATA_POLICY.md) · [Locked Task 2 configuration](../configs/task2.yaml)
