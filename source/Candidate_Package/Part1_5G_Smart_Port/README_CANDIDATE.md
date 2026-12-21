# Take-home exercise 3: is 5G really needed? Remote cranes at a smart port

*The format follows the "Wireless Innovation Challenge" (REV WIC 2026, theme "Đổi mới sáng tạo trong ứng dụng công nghệ 5G"). This exercise is not affiliated with the competition, and all data is synthetic.*

**Time budget:** about 8–10 hours, submitted together with Part 2 (see the deadline in the package README). **Tools:** any. AI assistants are allowed if you declare how you used them.
Read `PRIMER.md` first.

---

## 1. The problem

A container terminal in Vietnam wants to operate cranes **remotely** from a control room. Operators would sit in an air-conditioned room instead of a cabin 40 m up. That is safer, means less fatigue, and makes it easier to hire. It also wants to run **AGVs** (driverless vehicles) between the quay and the yard.

Remote operation needs a wireless link that is fast in the **uplink** (camera video from the crane) and **reliable at low latency** (control commands). Several options are on the table:
- the public mobile network: LTE, 5G NSA, or 5G SA (standalone);
- a private Wi-Fi 6 network;
- a mix.

The port ran a 14-day measurement campaign with probes mounted on 12 machines. Management asks you:

> **"Which connectivity should we use for which machine, what evidence supports it, and what do we do when the link degrades?"**

The competition's rules apply: **show** why 5G is needed rather than assume it. Compare it honestly with 4G and Wi-Fi. Do not assume network slicing or guaranteed QoS exists on a public network. Give a fallback plan.

## 2. Files

| file | what it is |
|---|---|
| `devices.csv` | 12 probe devices. Types: `quay_crane` (C01–C04, rail-mounted along the quay), `yard_crane` (R01–R04, move along yard rows), `agv` (A01–A04, drive between quay and yard) |
| `requirements.csv` | per device type: minimum UL Mbps and the % of time it must be met; maximum RTT and the percentile at which it must hold |
| `sites.csv` | positions of the 2 public macro sites (LTE + NR n78) and 8 Wi-Fi 6 APs. Local coordinates in m: quay edge at y = 0, sea at y < 0 |
| `sessions.csv` | one row per 10-minute test session: device, technology, start/end, `status` (`completed`, `aborted` = link lost, or `held_out` = used in Task 3) |
| `measurements.csv.gz` | 1 Hz KPIs: `ts_local, device_id, tech, serving, x_m, y_m, rsrp_dbm, sinr_db, ul_mbps, dl_mbps, rtt_ms, owd_ul_ms, pkt_loss_pct` |
| `ship_calls.csv` | vessel berthing schedule from the port's operations system: berth start/end, quay span occupied, length, air draft |
| `pqos_queries.csv`, `pqos_history.csv.gz` | Task 3. Each query has the previous 60 s of KPIs from a quay crane on NR_SA |

Timestamps in `measurements` and `sessions` are **local time (UTC+7)**. Check every other source yourself.

The data is realistic, so it is not clean, and the campaign was not designed by a statistician. Part of the job is to find what is wrong and to say how it affects the conclusions.

## 3. Tasks

### Task 1: Data audit (20 %)
- Profile the campaign: what was measured, where, when, and how much.
- List every data or **campaign-design** issue you find. For each one, give evidence, the likely cause, and how you handled it.
- Explain which comparisons between technologies are fair, and which are not.

### Task 2: Feasibility evidence (30 %)
For each **device type × technology**, decide whether the requirement in `requirements.csv` is met. Use the right statistics:
- availability as a % of time;
- the RTT at the **required percentile**, not the mean;
- link losses.

Then go further:
- Where and when does it fail, and why? Use the geometry, the time of day, and the ship schedule.
- How sure are you? Do you have enough samples to verify a 99.9 % or 99.99 % target? If not, say what you would need.
- Give a **recommendation per device type**: which technology or combination, and what has to change (extra cells, private 5G, edge computing, an operator SLA), with the **assumptions** stated.

### Task 3: AI predictive QoS (25 %)
The crane's remote-control software can slow down or pause a move safely if it gets **≥ 10 s of warning** before the link degrades. Build an early-warning model:
- Each query in `pqos_queries.csv` is a moment when a quay crane on NR_SA has a **healthy** link (UL ≥ 40 Mbps for the last 10 s).
- Using only the 60 s of history in `pqos_history.csv.gz`, plus anything else known at that moment, predict
  **P(UL < 30 Mbps at any second in the next 10 s, or the link is lost)**.
- Build your training data from `measurements.csv.gz` the same way, and explain how you avoided leakage.
- Report PR-AUC and recall at a fixed false-alarm rate, against a simple baseline. Explain what drives the predictions.

### Task 4: Competition-style proposal (15 %)
Write a **2-page proposal** as if submitting Round 1 of WIC, covering:
- the problem and its Vietnamese context;
- the users, and what evidence of their need you would collect;
- the architecture;
- the role of 5G vs. 4G / Wi-Fi;
- the fallback plan;
- **safety, ethics and responsible AI**: what happens if the prediction is wrong, and who is accountable;
- next steps, and a pilot plan with measurable KPIs.

### Communication (10 %)
Clarity, honesty about limitations, reproducibility.

## 4. Submission
1. **Code repository.** One command must regenerate every table and figure plus `pqos_predictions.csv`.
2. **`pqos_predictions.csv`** with columns `query_id,p_drop` (a probability from 0 to 1), one row per query.
3. **Report**, at most 5 pages: Tasks 1–3 plus the feasibility table.
4. **Proposal**, 2 pages (Task 4).
5. **Slides**, at most 8, for 10 minutes of presentation and 5 minutes of questions, as in the competition final. A further 20 minutes of technical defense follows.

## 5. Rules
- Do not use information from after a query's timestamp for Task 3.
- Declare AI-assistant use: which tool, for what, and what you verified yourself.
- You will be asked to explain and change any line of your code during the defense.
