# Data dictionary and source inventory

Inputs are under `source/Candidate_Package/Part1_5G_Smart_Port/`. Counts are physical CSV data records obtained from a UTF-8 CSV scan with gzip decoding where needed. They precede uniqueness, link, admissibility and coverage checks. Grain, parsed types and keys below describe the input contract audited in Task 1. CSV headers were inspected directly. SHA-256 values are recorded in [the Task 1 manifest](../outputs/task1/artifact_manifest.csv).

| Dataset | Rows | Grain and key to validate |
|---|---:|---|
| `devices.csv` | 12 | Probe device, `device_id` |
| `requirements.csv` | 3 | Machine class, `device_type` |
| `sites.csv` | 10 | Site or AP, `site_id` |
| `sessions.csv` | 840 | Nominal 10-minute campaign session, `session_id` |
| `measurements.csv.gz` | 329,524 | Nominal 1 Hz measurement, candidate `session_id, ts_local` |
| `ship_calls.csv` | 34 | Berth call, `call_id` |
| `pqos_queries.csv` | 3,455 | Prediction request, `query_id` |
| `pqos_history.csv.gz` | 207,300 | Query-relative nominal 1 Hz history, candidate `query_id, rel_s` with timestamp consistency |

## Reference and session fields

| File | Columns | Meaning and planned parsed type |
|---|---|---|
| Devices | `device_id`, `device_type`, `use_case` | String identifier, categorical machine type, text use case. The brief specifies C01–C04 quay cranes, R01–R04 yard cranes and A01–A04 AGVs. |
| Requirements | `device_type`, `ul_min_mbps`, `ul_availability_pct`, `rtt_max_ms`, `rtt_percentile` | Machine class, minimum UL throughput (Mbps), minimum percentage of eligible time, maximum RTT (ms), required percentile on the 0–100 scale. Numeric thresholds. |
| Sites | `site_id`, `kind`, `x_m`, `y_m` | Site/AP identifier, site category, numeric local coordinates in meters. The brief describes two public macros and eight Wi-Fi APs. Quay edge is y=0 and sea y<0. |
| Sessions | `session_id`, `device_id`, `tech`, `start_local`, `end_local`, `status` | String identifiers, categorical technology, UTC+7 timestamps, status. `completed`, `aborted` (link lost), or `held_out` (Task 3). Validate endpoint semantics and excluded exposure. |
| Ship calls | `call_id`, `berth_start_utc`, `berth_end_utc`, `quay_x_from_m`, `quay_x_to_m`, `loa_m`, `air_draft_m` | String call identifier, berth UTC timestamps, numeric quay span limits, length overall and air draft in meters. Schedule is a potential exposure proxy. |
| Queries | `query_id`, `device_id`, `session_id`, `t_query_local` | String IDs and query cutoff timestamp. Healthy quay crane on NR_SA per brief. No outcome column supplied. |
| Measurements | `session_id`, `ts_local` and shared KPI fields below | Session ID and stated UTC+7 sample timestamp. `session_id` is in the header and omitted from the README's inline column list. |
| History | `query_id`, `rel_s`, `ts_local` and shared KPI fields below | Query ID, signed relative second (integer candidate), and sample timestamp. Verify actual offsets, intended endpoint and alignment with query cutoff. |

## Shared measurement and history fields

| Fields | Meaning |
|---|---|
| `device_id`, `tech`, `serving` | Device ID, technology, and serving cell/AP identifier. Observed technology vocabulary in measurements is LTE, NR_NSA, NR_SA and WIFI6. Verify serving-to-site mapping and applicability by technology before requiring a direct site ID match. |
| `x_m`, `y_m` | Numeric local position in meters. |
| `rsrp_dbm`, `sinr_db` | Reference signal received power (dBm), signal-to-interference-plus-noise ratio (dB). Check how the generator encodes Wi-Fi applicability. |
| `ul_mbps`, `dl_mbps` | Measured uplink and downlink throughput (Mbps). |
| `rtt_ms`, `owd_ul_ms` | Round-trip latency and one-way uplink delay (ms). Verify measurement method and missing or timeout encoding. |
| `pkt_loss_pct` | Packet-loss percent on the 0–100 scale. |

## Official service thresholds

| Device type | UL floor | UL availability | RTT ceiling | Required RTT percentile |
|---|---:|---:|---:|---:|
| quay_crane | 30 Mbps | 99.0% | 50 ms | 99.9 |
| yard_crane | 20 Mbps | 99.0% | 50 ms | 99.9 |
| agv | 2 Mbps | 99.9% | 30 ms | 99.99 |

The first values inspected in `ship_calls.csv` use a UTC `Z` suffix. Query and history samples use unoffset local-style strings. Confirm UTC+7 against relative offsets and session links, retain raw timestamps, convert validated timestamps to UTC for joins and use local time for time-of-day effects. Audit measurements against sessions and devices, session-to-device/technology consistency, requirements per class, history against query cutoffs, and serving aliases before geometry joins. Berth time and position joins need interval semantics and overlapping-call handling. No supplied schema declares null, sentinel, duplicate or packet-timing policy. [Official file descriptions](../source/Candidate_Package/Part1_5G_Smart_Port/README_CANDIDATE.md#2-files) · [Service thresholds](../source/Candidate_Package/Part1_5G_Smart_Port/requirements.csv)
