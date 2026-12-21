# Task 2 legacy reuse ledger

| Prior-work ID and disposition | Prior source and purpose (read-only, not redistributed) | Task 2 adaptation and verification |
|---|---|---|
| L01 REUSED | `research_executor/audit/hashes.py`, streaming SHA-256 | Reuse the local Task 1 copy of the pure primitive. Check Task 1 manifests, published evidence hashes and archive members. |
| L09 REUSED THROUGH TASK 1 AND ADAPTED | `prior-work/VSEF/pit-h5/h5_core.py`, common-support accounting across market predictions | Reuse locked Task 1 support outputs and local context keys. Check exact arm row counts and KPI-filtered eligibility. Financial market identifiers, prediction metrics and trading-date estimands are absent. Tests verify standardized differences and suppression. |
| L11 ADAPTED | `prior-work/VSEF/financial_ml_transferability/inference/bootstrap.py`, circular date sampling and callback | Sample intact circular date blocks and accumulate date multiplicities on the aligned panel. Replaces the finance callback and return/loss outcomes. Tests cover block adjacency, total multiplicity, fixed seed and shared draws. |
| L12 ADAPTED CONCEPT | `prior-work/RAIDS/statistics.py`, `cluster_bootstrap` | Retain entire co-exposure clusters and shared resampling draws. Use dates containing devices and technologies in place of individually sampled securities or sessions. Verify ratio pooling and validity screens. |
| L14, L15, L23 REUSED THROUGH TASK 1 | `prior-work/RAIDS/validation.py`, `acceptance.py` and `prior-work/VSEF/financial_ml_transferability/reporting/manifest.py` | Use local source verification, staged publication and fail-closed manifest checks. Preserve Task 1 outputs and record portable paths and exact package versions. |
| Prior inference audit REFERENCE_ONLY | Prior-work inference audit record (not included) | Historical bootstrap provenance caution. Record RNG seed, policy, generated evidence and repeat checks. Financial result tables and p-values are outside scope. |

Prior-work repositories were read only and are not redistributed. Numerical evidence comes from TEMIX inputs and local code. No external runtime imports are required.
