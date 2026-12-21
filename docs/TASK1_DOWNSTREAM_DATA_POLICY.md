# Task 1 downstream data policy

The original archive and extracted files are the authoritative inputs. `source_row` is the one-based CSV data-record ordinal after the header. All derived timestamps use UTC. The original session and measurement timestamp strings remain in their Parquet tables. Queries and histories retain a pointer to their original timestamp string via source file and row ordinal. Query/history UTC+7 is an explicit assumption. Timestamp offsets, source session bounds and query mapping are consistent with it. They do not independently prove that timezone. Berth call fields carry explicit UTC `Z` timestamps.

## Lineage and joins

```mermaid
flowchart LR
  D[Devices] -->|device_id many-to-one| S[Sessions]
  D -->|device_id many-to-one| M[Campaign measurements]
  D -->|device_id many-to-one| Q[Held-out query anchors]
  R[Requirements] -->|device_type many-to-one| D
  S -->|session_id many-to-one| M
  S -->|session_id many-to-one| Q
  Q -->|query_id many-to-one| H[Held-out query history]
  D -->|device_id many-to-one| H
  B[Macro sites] -->|exact serving ID| M
  B -->|exact serving ID| H
  W[Individual Wi-Fi sites] -. generic AP label leaves exact site unresolved .-> M
  C[Ship-call schedule] -->|UTC interval and quay x span; count in place| M
  M --> A[Audited measurements]
  M --> T[Audited sessions]
  S --> T
  M --> E[Purpose-specific eligibility]
  Q --> E
  H --> E
```

Each dimensional join audits left/right rows, output rows, mismatched keys and cardinality. Multiple matching ship calls are counted in place. Their binary indicator is a retrospective exposure proxy. Quayside means a reported point with 0 ≤ y ≤ 40 m outside the suspect coordinate origin. Presence uses half-open berth time and inclusive x span. Inland points are marked `not_applicable`. Exact AP identity, roaming, vessel occlusion, workload and operational mode are not established. The mobility proxy indicates reported coordinate changes over adjacent valid seconds and has no direct operating-mode interpretation.

## Denominators and eligibility

| Use | Eligible records / time | Excluded or separate sensitivity |
|---|---|---|
| Campaign profile | Report source rows and distinct linked session-seconds separately. `grid_eligible` marks one linked presence per valid second. `descriptive_eligible` additionally bars unresolved duplicate payloads from value summaries. | Retain all raw records with duplicate and conflict flags. Session roster totals count every distinct session, with held-out status visible separately. |
| Throughput | `throughput_eligible` uses non-conflicting, finite, nonnegative recorded UL, with a strict primary screen for UL >500 Mbps. Include recorded zero UL as a measurement. | The screen is diagnostic and based on the conspicuous high-magnitude integer regime, not a network threshold. Publish as-recorded observed exposure alongside strict estimates and treat screened seconds as unknown in availability bounds. Do not divide or convert without provenance. DL remains available subject to its own numeric flags. |
| Latency | `latency_eligible` uses finite positive RTT at one sample per linked session-second. Retain high RTT. Use that observed denominator when stating the empirical percentile. | Negative OWD is physically invalid. Clock/probe metadata for other OWD values and cross-technology radio metric semantics remain unresolved. No OWD correction or substitution for RTT. |
| Availability and reliability | Session abort frequency uses aborted divided by all non-held-out sessions. Recorded-time exposure uses the half-open `[start_utc,end_utc)` grid, with unique observed presence, missing scheduled seconds, observed UL/packet minima where relevant and aborts separately. `availability_observation_eligible` means valid packet-loss telemetry and can differ from throughput eligibility. | Observation success in the roster means an observed, usable telemetry record for the relevant KPI. It does not establish service-threshold success. A zero UL value and a session-level abort are distinct. Treat unknown within-window seconds as unknown. For the nominal 600-second scenario keep post-abort seconds unknown, with pessimistic and optimistic assumptions reported explicitly if analysed. A conservative failure-at-abort event scenario may mark the known session loss event. It cannot locate precise onset or prove all remaining seconds failed. |
| Context-based comparison | `fair_comparison_context_eligible` uses valid context independent of realized QoS. Limit analyses to strata in `common_support.csv` and recheck coverage after any KPI-specific filtering. | The (0,0) sentinel candidate is excluded from context strata only. Large coordinate steps are flagged, with endpoint positions retained. Do not infer mobility for flagged steps. Report sensitivity to location flags if spatial assumptions materially affect a finding. |
| Predictive QoS development | `pqos_development_sample_eligible` is a usable NR_SA quay-crane UL sample from the non-held-out campaign. It excludes the same-device time embargo. | This is sample-level eligibility. Later independently validate consecutive past feature grids and complete forward labels. Positive evidence, ordinary missingness, verified session loss and horizon truncation need separate treatment. Use intact sessions, purge feature and label footprints, and check same-device time overlap across folds. |
| Held-out inference | `heldout_inference_eligible` on query rows means correct device/session/technology, exactly 60 valid rows at relative seconds −59…0 and healthy UL over −9…0. | Query and history rows are excluded from development; overlapping query windows are repeated exposures. Roster-only held-out sessions have no requested prediction. The embargo covers same-device timestamps from held-out start to the later of nominal start+600 s and last supplied query+11 s, exclusive. This guard is conservative and actual held-out ending is unknown. |

The three required Parquet files are `audited_measurements.parquet` (all campaign CSV rows), `audited_sessions.parquet` (all roster rows), and `analysis_eligibility.parquet` (one source-linked record per campaign sample, query or query-history row). Eligibility for an inapplicable grain is null. `source_dataset, source_row` uniquely identifies the source record. Numeric source fields are retained without unit correction. Rows with an invalid parsed value remain traceable to their raw value through the source ordinal.

## Locked comparison rule

The classification rule was written to [task1.yaml](../configs/task1.yaml) before the final pair classifications were generated. The source contains no prescribed overlap threshold. These minimum coverage rules provide transparent screening and carry no power or causal guarantee.

- **A, unconditional description.** Use recorded eligible non-held-out exposure by technology within each device type. Both arms with data are COMPARABLE for descriptions of their own recorded populations. This classification authorizes no common-population performance conclusion.
- **B, coarse stratification.** Use same region type, six-hour local time band and schedule-based ship exposure category within device type. Keep strata observed in both technology arms.
- **C, fine common support.** Add identical device, local date and 300 m along-quay band to B. This is coarsened common support, with no one-to-one session matching. Each cell preserves original session counts and exact retained/excluded exposure.
- B/C are CONDITIONALLY_COMPARABLE only with at least two shared bins, three distinct sessions and two local days in each arm, and at least 10% of eligible observations in each arm. Both arms present with zero shared strata is NOT_COMPARABLE. Missing arm or insufficient overlap is INSUFFICIENT_EVIDENCE.
- Report unique sessions across supported strata without adding per-stratum session counts. Session weight, observed-time weight and same-device overlap are separate. Unobserved network load and selection, concurrent sessions and exact equipment calibration remain plausible confounders. No conditioning on measured UL, latency, signal strength or session outcome defined the primary common-support strata.

## Tail evidence handoff

Observed RTT availability, per-cell cluster counts, nominal expected tail observations and empirical resolution are reported. Session counts are cluster counts. Shared devices, days and simultaneous exposures leave independence unestablished. The lag-1 diagnostic is the observed correlation between consecutive centered RTT samples within sessions. It is descriptive and does not estimate an effective independent sample count. Session-loss truncation can censor severe degradation. Use estimates only with their measured exposure and retain the recorded events and uncertainty in any approved later analysis.

## Task 3 and data handling

The source has supplied histories but no outcome labels for the query cohort. Treat ship data as retrospective until its availability at query time is proven. Record all feature cutoffs and the distinct ≥10-second actionable-warning requirement when developing model evaluation. Task 3 applies this policy with the locked chronological split and local CPU runtime. The reproduction pipeline requires no external transfer.
