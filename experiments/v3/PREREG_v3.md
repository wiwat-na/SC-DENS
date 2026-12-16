# Pre-registration v3: experiments requested by the draft-0.2 review (frozen 2026-12-15, before any run)

Purpose: answer review points M8 (boundary calibration with valid uncertainty; least-favourable split null),
M11 (matched-estimand decomposition of the power gap to MODECLUS) and M15 (coverage-aware recovery metrics).
The SC-DENS configuration is the frozen v1.3 configuration (`sc-dens-prototype/frozen_config_v1.3.json`), unchanged.
None of these experiments can change the primary method, estimand, lambda = 1.5, BY or q = 0.05.
Code: `code/exp_v3.py` (hash in FROZEN.sha256). Any deviation will be reported in REPORT_v3.md.

## E1 Boundary-null calibration with replication ids (replaces the uncertainty in Table 2 of draft 0.2)
- Scenarios H1, H3, U2, U3 at n = 2000, 500 replications each, seeds 9,000,000 + 100,000 * i + r (i = index in E12_SCEN).
- Each sub-null H0jk is tested at lambda_jk = true R_jk (true masses by the midpoint rule of truth.py).
- Report P(p_jk <= alpha), alpha in {.01,.05,.10}, with (a) a 95% percentile interval from a replication-cluster
  bootstrap (4000 resamples of replications, seed 20261215) and (b) an exact Clopper-Pearson interval using one
  sub-p-value per replication chosen uniformly at random (rng seeded by the replication seed).
- Criterion (as in v1.3): upper bootstrap bound <= alpha + 0.02.

## E2 Least-favourable split null with multiple hypotheses (new)
- Same data sets as E1 plus A1, A3 and H2 (500 replications each; same seed rule).
- For each candidate j: lambda_j = min_k R_jk, so the weaker side is on its boundary and the other side is at or
  beyond it; p_j = max_k p_jk at lambda_j; BY over all candidates of the replication. Every hypothesis is null,
  so FDP = 1{any rejection}.
- Report P(any BY rejection) at q = .05 and .10 with exact one-sided 95% upper bound over replications with >= 1 candidate.
- Criterion: upper bound <= q + 0.02.

## E3 Matched-estimand decomposition (new; diagnostic, no new confirmatory claim)
- Data sets: benchmark-v2 cells A1 n = 200/500/2000, A5, H2, H4 (n = 2000) and the trap T7 (n = 2000);
  first 200 replications, identical seeds and split 0 of benchmark v2, so variant V0 reproduces SC1 exactly.
- Regions are always those fixed on D by the frozen configuration. Variants:
  V0 exact binomial, lambda 1.5, BY, validation half (= SC1);
  V1 one-sided normal approximation to the same binomial comparison, lambda 1.5, BY, half;
  V2 exact, lambda 1.0, BY, half (sensitivity of the margin, not a change of the primary);
  V3 exact, lambda 1.5, unadjusted at .05 (diagnostic; no FDR claim);
  V4 exact, lambda 1.5, BY, validation = an independent sample of size n (oracle doubling of N, regions unchanged);
  V5 normal, lambda 1.0, unadjusted, size-n validation (most liberal combination; diagnostic).
- Report end-to-end recovery (T7: P(K_hat >= 2)) per variant, paired differences to V0 with exact McNemar tests,
  and the MC20 value from benchmark v2 on the same data sets. Interpretation is descriptive: the share of the
  V0-to-MC20 gap closed by each variant.

## E4 Coverage-aware recovery metrics (new; sensitivity metric, frozen metric still reported)
- Benchmark-v2 power cells A1 n = 200/500/2000, A5, H2, H4; first 100 replications; SC1, SCXF and MC20 (rerun to
  keep labels; must reproduce the stored v2 decision).
- Metrics on the points each method labels (SC-DENS: the discovery half of the run that produced the partition;
  MC20: all points), background points excluded: coverage, minimum per-component recall, ARI (unassigned points
  as one extra label), and recovery requiring coverage >= 0.5. With K_hat = 1 the labelled sample is one group.
- Report means; coverage and minimum recall also among replications with K_hat >= 2.
