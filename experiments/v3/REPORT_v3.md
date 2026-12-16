# Experiments v3: results (run 2026-12-15, protocol PREREG_v3.md, hashes FROZEN.sha256)

No deviations from the protocol. Full tables: results/tables_v3.md; summary: results/summary_v3.json.
Per-replication output: results/e12.jsonl (E1/E2), e3.jsonl, e4.jsonl. Analysis: code/analyze_v3.py.

* E1 boundary calibration (H1, H3, U2, U3; 500 replications): all cluster-bootstrap upper bounds within alpha + 0.02;
  largest 0.102 at alpha = 0.10 (H3). Criterion met.
* E2 least-favourable split null (one side on its boundary, BY over all candidates): P(any rejection) <= 0.022 at q = .05
  and <= 0.046 at q = .10; largest exact upper bound 0.065 (H3, q = .10). Criterion met.
* E3 matched-estimand decomposition (same D-fixed regions; V0 reproduced benchmark-v2 SC1 on 1400/1400 data sets):
  the margin lambda = 1.5 is the largest single source of the power gap (A1 n = 500: 0.43 -> 0.90 at lambda = 1),
  then the halved validation sample (0.43 -> 0.695 with an independent full-size validation sample); the exact
  binomial versus a normal approximation (+0.05) and BY versus no adjustment (+0.02) are small. The margin also
  buys semantics: at lambda = 1 the dense-bridge trap T7 is split in 12% of replications and rings H2 are over-split
  (recovery 0.885 -> 0.345). The most liberal combination (normal, lambda = 1, unadjusted, size-n validation) is
  close to MC20 on A1 (0.965 vs 0.995) and splits T7 in 40.5% (MC20 34%).
* E4 coverage: MC20 reran with identical decisions (100%). Coverage-aware recovery (coverage >= 0.5) equals the frozen
  recovery in every cell for every method, so the frozen metric did not favour SC-DENS through discarding points.
  SC-DENS labels only its discovery half and, given K_hat >= 2, covers 73-79% of it on A1 against 97-99% for MC20;
  ARI is correspondingly lower.
* Post hoc (added after the run, not pre-registered; code/posthoc_e2_strong.py): E2 with the stronger side made
  arbitrarily strong (p_j = weaker side's boundary p-value). Rates 0.004-0.045 at q = .05 and 0.014-0.086 at q = .10,
  all below q; one exact upper bound slightly above q + 0.02 (U2, q = .10: 0.086, upper 0.124, 221 replications).
* Re-analyses of earlier results for draft 0.3 (no new data): code/reanalysis_table1.py (Table 2),
  reanalysis_table3.py (Table 4, paired subset), reanalysis_fig2_tableS2.py (Figure 2 / Table S2, seed-block bootstrap),
  make_ledger.py (Table S5), export_scenarios.py (results/scenarios.json).
