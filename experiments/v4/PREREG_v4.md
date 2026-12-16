# PREREG v4: calibration rerun after the draft-0.3 independent review (written 2026-12-16, before running)

Status: protocol-deviation correction of v3 E1/E2. Not a new confirmatory study; the frozen SC-DENS
configuration, lambda=1.5, BY and rho=0.5 are unchanged. Data sets, seeds (9,000,000+) and D/V splits are
identical to v3 E12 (`calib_v4.py` reuses `exp_v3.py`).

## Deviations corrected
- **M1 (E2 family).** v3 dropped candidates with an empty core or band before BY (215 candidates in 210 of
  3500 replications). v4 keeps every candidate of `discover(D)` in the family with p=1, as Section 3.3 states.
- **M2 (E1 selection).** v3 skipped sub-tests with M_k=0 (a V event) and the analysis then picked one
  p-value among the remaining ones. v4 fixes the sub-test from D before V is read: the first candidate with
  non-empty core and band, side chosen by `default_rng([seed,1])`; p=1 if M_k=0.
- **Boundary integration.** v3 boundaries used midpoint integration with g=4 sub-points per axis. v4 also
  records g=16 and g=32 and reports (i) the relative change of every ratio and (ii) all rates recomputed with
  g=32 boundaries. Results are called "numerical boundary calibration".
- **Naming (M3).** "least-favourable" becomes "split-boundary configuration" (weaker side on its boundary,
  stronger side at its true ratio); the post hoc weaker-side-only rule is a "conservative-envelope stress test".

## Analyses (all reported, unconditional over 500 reps per scenario and conditional on >=1 testable candidate)
- E1': rate of p <= alpha for alpha in {.01,.05,.10}, one D-chosen sub-test per rep, exact CP 95% interval;
  pass if the upper bound <= alpha + 0.02 (as v3).
- E1'': all sub-tests of testable candidates with p=1 for M_k=0, cluster bootstrap by rep (secondary).
- E2': P(any BY rejection) at q in {.05,.10} with BY over m = all candidates; pass if exact upper 95% <= q + 0.02.
- E2'' (stress test): same with p_j = weaker-side p-value only. Reported, no pass criterion.
- Counts: m_full, m_valid per rep; rejections before/after padding.

## Addendum (2026-12-16, before running): E4 coverage re-run (review M5)
`code/e4_v4.py` re-runs v3 E4 on the same 600 data sets and splits and adds full-sample coverage
(validation points unassigned for SC-DENS), metrics on the common discovery subset D for SC1/SCXF and
MC20, and ARI on foreground points (as pre-registered in v3) besides all-point ARI (as v3 code computed).
Descriptive only; no pass criterion.
