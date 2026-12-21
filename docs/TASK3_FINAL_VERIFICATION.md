# Task 3.1 — Final verification

**PASS_WITH_WARNINGS.** The frozen Logistic Regression, official submission and operating thresholds remain the Task 3 outputs. This addendum qualifies how the benchmark and operational rates should be read. [Original execution report](TASK3_FINAL_EXECUTION_REPORT.md)

## 1. Recall at a common empirical false-positive budget

The retrospective ROC uses the same 790 positive and 13,617 negative anchors for every family. For each budget, it accepts score groups in decreasing order up to the last whole group allowed by the integer false-positive count. Ties stay together, with no random allocation or interpolation. A constant score can emit no alarms at all three budgets. Every point agrees with an independent call to scikit-learn's full ROC function.

| Model | ≤1% recall / FPR | ≤5% recall / FPR | ≤10% recall / FPR |
| --- | --- | --- | --- |
| M0 | 0.00% / 0.0000% | 0.00% / 0.0000% | 0.00% / 0.0000% |
| M1 | 1.01% / 0.9988% | 8.10% / 4.9938% | 16.96% / 9.9949% |
| M2 | 20.76% / 0.9988% | 35.19% / 4.9938% | 44.05% / 9.9949% |
| M2_WEIGHTED | 16.96% / 0.9988% | 32.78% / 4.9938% | 40.89% / 9.9949% |
| M3 | 23.67% / 0.9988% | 36.46% / 4.9717% | 41.01% / 9.9949% |
| M4 | 27.59% / 0.9988% | 38.10% / 4.9938% | 44.18% / 9.9949% |

These thresholds were derived using the evaluation labels, so they describe retrospective discrimination. For the prospective-threshold simulation, the cutoff was chosen on the earlier operating day. The locked M2 cutoff targeting 5% attained **37.72% recall at 6.10% FPR** in the later block. The retrospective cutoffs carry no deployment or selection authority. [Fixed-FPR detail](../outputs/task3/fixed_fpr_comparison.csv) · [Original locked operating benchmark](../outputs/task3/operating_thresholds_evaluation.csv)

## 2. Why the ablation differs

| Feature set | Features | Forward AP | Temporal AP | Fit missing cells | Temporal missing cells | Temporal constant / near-constant |
| --- | --- | --- | --- | --- | --- | --- |
| full | 278 | 0.5291 | 0.3002 | 270 (0.0048%) | 168 (0.0042%) | 5 / 0 |
| long_30_to_60 | 117 | 0.4951 | 0.3240 | 270 (0.0113%) | 168 (0.0100%) | 3 / 0 |
| no_spatial | 269 | 0.5121 | 0.3165 | 0 (0.0000%) | 0 (0.0000%) | 0 / 0 |
| short_1_to_20 | 172 | 0.1367 | 0.0565 | 270 (0.0077%) | 168 (0.0068%) | 3 / 0 |
| throughput | 125 | 0.5160 | 0.3209 | 0 (0.0000%) | 0 (0.0000%) | 0 / 0 |

The short variant uses lookbacks of 1–20 seconds inclusive. The current + long variant uses the current measurements and lookbacks of 30–60 seconds inclusive. Both include the same 13 one-second variables. Their rolling, lagged and serving-context variables differ. The full set includes both arms and the two 20-second lag predictors, which have a 21-second inclusive lookback. Temporal constants are all spatial or serving-context predictors. These are comparisons of feature sets with different dimensions, so they do not isolate window length or identify the contribution of an individual variable.

Every arm used the same 20,390 fit labels and 14,407 temporal labels. Independent calculation checked all 278 registry entries on 147 observed histories, using explicit trailing windows through the anchor and verifying the source-second linkage. The verification independently matched the 14,407 observed labels plus 211 unresolved anchors to timestamps and future outcomes. The chronological role footprints and sessions were disjoint. Near-constant means a nonconstant predictor with at least 99% of its observed values in a single value.

Every variant used the same L2 coefficient `C=0.15`, unweighted LBFGS, training-only median imputation and scaling. Independently computed medians and scale moments matched. Independent float32 preprocessing agreed to within an absolute probability difference of 8e-07. Score replay used the original estimator preprocessing. Short AP was 0.056514 before sigmoid and 0.056514 after it, close to the observed prevalence of 5.48% in the temporal block. The missingness, variance and alignment checks expose no failure that explains the short arm. The scores support a much weaker ranking with its short-feature set in this period.

| Local date | Short AP | Current + long AP | Full AP |
| --- | --- | --- | --- |
| 2026-10-12 | 0.0482 | 0.3778 | 0.3478 |
| 2026-10-13 | 0.0639 | 0.3894 | 0.3479 |
| 2026-10-14 | 0.1345 | 0.0979 | 0.1091 |

Current + long beat full on aggregate temporal AP by 0.0239, while full led by 0.0340 in the earlier forward benchmark that informed the frozen decision. Window content, covariance among features and performance variation across dates limit an attribution of this reversal. [Ablation audit and predictor profiles](../outputs/task3/ablation_verification.csv)

## 3. Operational warning accounting

Rebuilt episode onsets from consecutive audited UL readings and reconstructed the next 10 seconds for every healthy anchor. Each anchor is credited to the first observed onset in its future window.

| Metric | Numerator / denominator | Recall |
| --- | --- | --- |
| Detected, unconditional | 50 / 477 observed-onset episodes | 10.48% |
| Detected, conditional on opportunity | 50 / 103 episodes with an eligible anchor assigned | 48.54% |
| Exactly 10 seconds, unconditional | 29 / 477 observed-onset episodes | 6.08% |
| Exactly 10 seconds, conditional on opportunity | 29 / 81 with an eligible anchor assigned at −10 s | 35.80% |

Of the 477 episodes, 53 had an assigned opportunity but no alarm. The 374 episodes without an assigned opportunity comprise 344 with no eligible anchor in the preceding 10 seconds and 30 whose eligible anchors were credited to earlier onsets. Of the 81 episodes with an assigned −10 s opportunity, 52 had no timely alarm. A further 27 episodes had an eligible −10 s anchor credited to an earlier onset. The published convention credits a forecast once to its first observed event.

A false-alarm cluster is a maximal run of consecutive one-second false alarms within one session. An ineligible second, a negative second without an alarm, a positive second, an unresolved second or a session boundary ends the run. 830 false-alarm seconds form **253 clusters**. The denominator is 14,407 eligible labelled session-seconds (4.001944 session-hours), including both classes and counting concurrent sessions separately. The result is **63.22 clusters per labelled session-hour**. Of 14,618 eligible session-seconds, 211 were unresolved, including 10 that alarmed. They were excluded from that rate. 5 already-low trace starts and 7 documented loss sessions without timely onset evidence are reported separately. [Event reconciliation](../outputs/task3/event_metric_reconciliation.csv)

The episode recall, alarm rate, three-day evaluation and unmeasured end-to-end actuation time limit the evidence to a research benchmark. A timestamp lead of 10 seconds leaves zero measured margin for sensing, transmission, decision or actuation.

## 4. Target and evidence still needed

The frozen probabilities estimate the observed **UL <30 Mbps within (t, t+10 s]** proxy among eligible NR_SA quay-crane anchors. The official composite includes link loss. The session abort marker and missing telemetry do not identify a loss onset or distinguish a verified disconnection from absent monitoring during a particular ten-second interval.

The composite requires synchronized timestamped loss and recovery telemetry linked to session, device and network IDs. The clock convention, offset and timestamp resolution must support second-level matching to UL samples. For each event, retain direct loss detection or a reliable last-confirmed-up/first-confirmed-down interval, plus enough heartbeat coverage to distinguish an observed connected interval from missing monitoring. Classify a loss inside the forecast horizon only when its observed onset or entire admissible onset interval is inside that horizon. Preserve uncertainty for intervals spanning a boundary. A composite negative requires adequate connectivity monitoring over the entire horizon. [Candidate specification](../source/Candidate_Package/Part1_5G_Smart_Port/README_CANDIDATE.md) · [Original target definition](TASK3_TARGET_DEFINITION.md)

## 5. Integrity and reproduction

Checked SHA-256 for 185 paths before and after publication, including the Task 3 manifest itself. Individual baseline scores other than the saved Logistic Regression were not persisted. Reconstructed those scores locally with the exact frozen fit specification, stored tree rounds and calibration mode. Required agreement with previously published AP, Brier and operating-point counts before using the scores. The verifier issues no selection call, writes no model files and runs no official held-out inference.

| Protected artifact | SHA-256 |
| --- | --- |
| `deliverables/task3_model.joblib` | e2c36704639803f27f8141fab99624639aed7f5cd6b719dca8007083747353f1 |
| `deliverables/pqos_predictions.csv` | 4e263826720f24fbeec6d2a7d8b5d3ce395d1fd59be68f33ccaa34ba6a116f39 |
| `outputs/task3/final_model_selection.json` | 14b47191356b54e9be440e86709f42406555db24a8fdd696d482d1e8cb8b3c73 |

```powershell
.\.venv-task3\Scripts\python.exe -B scripts/verify_task3.py
```

The Task 4 proposal is delivered in `submission/`.
