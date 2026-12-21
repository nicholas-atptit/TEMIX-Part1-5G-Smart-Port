# Primer: 5G for industrial sites, in 15 minutes

## 1. Three 5G service families (ITU IMT-2020)
- **eMBB** (enhanced mobile broadband): high throughput. Crane cameras are an *uplink*-heavy eMBB case: 4 HD streams ≈ 25–30 Mbps.
- **URLLC** (ultra-reliable low latency): e.g. 99.999 % delivery within 1–10 ms. It needs specific network features and is rarely available on public networks today.
- **mMTC** (massive machine-type communications): many low-rate sensors. NB-IoT and LTE-M are often enough.

## 2. LTE vs. 5G NSA vs. 5G SA vs. Wi-Fi 6
- **LTE** has good coverage and is mature. Its uplink is limited (FDD, a narrower channel) and its latency is about 30–40 ms.
- **5G NSA** (non-standalone) puts the 5G radio on top of a 4G core. The control plane and often the uplink stay on LTE, so most of the latency gain is lost.
- **5G SA** (standalone) has a 5G core. It gives lower latency and supports slicing and QoS flows *if the operator offers them*.
  - At **n78** (3.5 GHz, TDD) the uplink gets only part of each frame, e.g. 30 %.
  - Massive-MIMO beamforming helps, but 3.5 GHz is blocked more easily than 1.8 GHz.
- **Wi-Fi 6** is private, cheap and fast. The weakness is **roaming**: moving between access points can interrupt traffic for hundreds of ms. It also uses unlicensed spectrum, so interference is possible.
- **Private 5G** (a campus network) needs dedicated spectrum or an operator arrangement. In Vietnam, spectrum use is licensed by the Radio Frequency Department (Cục Tần số vô tuyến điện).

## 3. What makes a radio link degrade at a port
- **Distance and blockage.** Steel container stacks (stacks change daily with yard occupancy) and **ships**: a crane working a vessel moves its trolley out over the ship, among tall stacks of containers.
- **Load.** A public network is shared with everyone nearby. Thousands of workers' phones at shift change consume capacity.
- **Mobility.** Handovers between cells, or Wi-Fi roaming between access points.

## 4. Reading reliability correctly
- A requirement like "RTT ≤ 50 ms at 99.9 %" means: in 99.9 % of samples, RTT is at most 50 ms. The **mean** says nothing about this.
- To *verify* a p-th percentile you need many samples. With n samples, about n·(1−p) of them are in the tail. Verifying 99.99 % needs about 10⁴ samples at minimum, and many more for confidence.
- Consecutive 1 Hz samples are correlated, so the *effective* sample size is smaller than the row count.
- A lost link is the worst possible latency. A session that ended early is evidence, not missing data.

## 5. Predictive QoS
Predictive QoS means forecasting a drop in link quality early enough that the application can adapt: lower the video bitrate, slow the crane, or pause safely.
- 3GPP supports it in the 5G core through the **NWDAF** analytics function (QoS sustainability analytics, Rel-17/18).
- 5GAA studies it for connected vehicles.
- The **O-RAN** architecture can host such models in the RIC.

A good warning system is judged by **recall at a tolerable false-alarm rate**. Too many false alarms, and the operators switch it off.

## 6. What the competition asks for (REV WIC 2026)
- A real Vietnamese problem, with evidence about the users.
- An explicit explanation of *which 5G mechanism* creates value, compared with 4G, Wi-Fi or NB-IoT. "5G is not always optimal."
- Stated assumptions about what depends on the operator.
- A fallback plan for when coverage, equipment, network configuration or budget is limited.
- Ethics, safety and responsible AI.
