# TEMIX GPU optimization

**Run status: COMPLETE_EXPLORATORY.**

## Executed evidence

- Device: Tesla T4, VRAM 15360 MiB.
- Utilization: 18.8% sampled mean, 369 MiB peak sampled. XGBoost CUDA hist. LightGBM device: gpu. Logistic Regression CPU.
- Active measured process runs: 3974.1 elapsed seconds, 5061.0 CPU seconds (127.3% of one logical core). Interrupted time before a checkpoint may be absent from process counters. GPU samples describe the whole allocated device.
- Predeclared seed counts observed: {'M2': 3, 'M3': 300, 'M4': 500}.

- M4: {'COMPLETE': 147, 'PRUNED': 93, 'FAIL': 0, 'RUNNING': 0}
- M3: {'COMPLETE': 22, 'PRUNED': 18, 'FAIL': 0, 'RUNNING': 0}
- M2: {'COMPLETE': 17, 'PRUNED': 3, 'FAIL': 0, 'RUNNING': 0}

## Model comparison and limits

Candidate: M2 / full with {'C': 0.07379427715007912, 'class_weight': None}. Development macro AP was 0.5351; the locked Logistic Regression replay was 0.5291. The tuned folds are reused and results are exploratory. The evidence does not justify automatic replacement.

Event coverage, exact 10-second warning, precision, Brier and recall at fixed false-alarm budgets are in model_comparison.csv when a candidate is finalized. Per-fold ROC and warnings use retrospective development cutoffs. Final calibration uses the earlier calibration block and cutoffs use the separate operating block. Fold and seed variability are descriptive, and repeated seeds are not independent observations. The previously inspected temporal evaluation block and official queries were excluded from the training bundle. The outcome remains observed UL degradation and lacks the independently timed link-loss component. Official inference is a separate local step after model selection and provenance checks.

## Evaluation scope and decision

The tuned Logistic Regression used the full feature set with `C=0.07379427715007912`, no class weighting and final seed `20351211`. On the two reused development folds, its macro AP was 0.5351 versus 0.5291 for the locked Logistic Regression replay. Macro recall at an empirical FPR cap of 5% was 58.57% versus 57.46%. Both achieved 4.98% macro FPR. The tuned Brier score was 0.03353 versus 0.03335. The candidate AP varied from 0.7157 on `forward_4` to 0.3544 on `forward_5`.

On the separate development day used to set the candidate threshold, the candidate and locked model each detected 20 of 316 observed-onset episodes, including 10 exactly ten seconds in advance. Of those episodes, 32 had an eligible prediction anchor and 28 had an eligible anchor exactly ten seconds before onset. The false-alarm burden was 42.37 versus 45.62 consecutive false-alert clusters per labelled session-hour. These thresholds are evaluated descriptively on the development data. Keep the official model as the submission baseline. The observed gains are small, event coverage is unchanged on the operating day, and independent temporal evidence is unavailable for this optimization.

Across the frozen seed lists, mean AP and its descriptive standard deviation were 0.46108 and 0.01054 for XGBoost, 0.43244 and 0.01992 for LightGBM, and 0.53507 and 0.00000 for Logistic Regression. All three Logistic Regression seeds returned the same score hash within each fold.

## Colab execution and artifact verification

- Training ran through the authorized Google Colab CLI 0.8.1 session. The uploaded bundle contained 28,303 development anchors. Its local and remote SHA-256 matched `fbf3f0adee21f31e5463d174e92ddad7334cc1f4a15995852fedab316b9c5e6a`.
- After 20 trials the remaining time estimate was 77.4 minutes, within the four-hour allowance. A submission deadline timestamp was unavailable. Actual active wall time was 66 minutes 14 seconds.
- The runtime could not access `/content/drive/MyDrive` after the mount flow. Verified CLI downloads to `.colab-checkpoint.tar.gz` provided persistent storage in the local optimization directory. The final checkpoint SHA-256 was `42354748b0e5650df992cd9846ee58666be2493754d526828d7a175671fefbac`. Its SQLite database matched all terminal CSV trial states. Seed and fold keys, model selection receipts and macro metrics also reconciled.
- Local inference normalized query identifiers across Pandas string storage types before checking exact identity and source order. It validated 192 protected paths in each of two runs. Both runs produced the same SHA-256 across 3,455 unique `query_id,p_drop` rows, `a0ee18bed7b600d0102c1af1145f33ae333f64a107ab591e4ad3a44bc48cd1cb`. The probability range was 0.000005440763 to 0.872848644343.
- SHA-256 of the locked model matched `e2c36704639803f27f8141fab99624639aed7f5cd6b719dca8007083747353f1`. SHA-256 of the official prediction CSV matched `4e263826720f24fbeec6d2a7d8b5d3ce395d1fd59be68f33ccaa34ba6a116f39`.
- The diagnostic figure was regenerated locally using the returned metrics. Its retrospective recall panel plots the three measured FPR budgets and distinguishes both folds. Hyperparameter bars show XGBoost's descriptive rank associations among completed trials. The original hosted figure is retained in the checkpoint archive.
- The Colab CLI confirmed termination of the TEMIX runtime after artifact and inference verification.

## Reproduction

Run training only from an authorized hosted T4 session. Use `colab new -s temix-opt --gpu T4` and `colab upload -s temix-opt outputs/task3_optimization/colab_training_bundle.zip /content/colab_training_bundle.zip`. In hosted Python via `colab exec -s temix-opt`, verify the ZIP and its member hashes, then extract to `/content/temix-input`. Install the pinned `requirements-colab.txt` in an isolated hosted environment. Launch the existing `run_colab.py` with `--bundle /content/colab_training_bundle.zip`, `--authorized-persistent-dir /content/temix-run` and the documented authorization reference. Mirror checkpoints to approved storage using `colab download`. To resume on another T4, restore the SQLite study database, the checkpoint state and seed results from the verified archive and use the original authorization reference and accelerator backend.

From the TEMIX root, score the returned candidate and redraw the diagnostics using the existing local Task 3 environment.

```powershell
.\.venv-task3\Scripts\python.exe -B outputs/task3_optimization/prepare_bundle.py --inference-from-authorized-return outputs/task3_optimization
.\.venv-task3\Scripts\python.exe -B outputs/task3_optimization/prepare_bundle.py --render-returned-diagnostics outputs/task3_optimization
```

