# Pre-registration: benchmark v2 (SC-DENS vs MODECLUS) + multi-split SC-DENS

Written and frozen on 12 December 2026, before any run counted here. The code that implements it is in `code/` (`bench_v2.py`, `multisplit.py`, `scen_v2.py`; MODECLUS = `../code/baselines.py`, the SAS-checked version). The SHA-256 of this file and of the code is recorded in `FROZEN.sha256` at freeze time. Changes after freezing are allowed only as documented deviations in the report.

## Aim
1. Test pre-specified settings where the approximate (range-of-normals) p-value of MODECLUS may be liberal, while SC-DENS has an exact finite-sample guarantee.
2. Test whether aggregating several splits recovers the power that SC-DENS loses by splitting, without losing validity.

## Methods (all fixed)
- **SC1**: SC-DENS single split, frozen config v1.3 (lambda 1.5, BY, rho .5), split 0 drawn from `default_rng([seed, 0])`.
- **SCXF** (cross-fit): split 0 and its D<->V swap; P(k) = min(1, 2 min(p_0(k), p_swap(k))).
- **SCMS** (multi-split): B = 20 splits `default_rng([seed, b])`; P(k) = min(1, 2 median_b p_b(k)) (Meinshausen, Meier & Buehlmann 2009, fixed gamma = .5).
  Here p_b(k) = smallest BY level giving >= k groups under the parent-child rule. K_hat = largest k with P(2..k) <= q. Exact validity holds for the claim "K_hat >= 2"; for k > 2 the rule is a heuristic and is checked empirically (M block).
- **MC20 (primary baseline)**: MODECLUS as in SAS/STAT "The MODECLUS Procedure" (Significance Tests), 20 radii (0.25-64 x k0 neighbours, geometric), JOIN, K = max over radii.
- **MC3 (secondary)**: same with 3 radii (0.5, 1, 2 x k0).
- Nominal level: alpha = q = .05 everywhere; additionally .10 in the null block (the SAS manual reports liberal error rates mainly at alpha >= .10 for 1D uniform).

## Cells (scenario, n, repetitions); seeds = 7,000,000 + 100,000 x cell + rep
| block | scenario | n | reps | outcome |
|---|---|---|---|---|
| Null | N1 uniform 1D (the case the SAS manual admits is liberal) | 50, 100, 200, 500, 1000 | 400 | FS = P(K_hat >= 2) |
| Null | N2 uniform 2D square | 100, 200, 500 | 400 | FS |
| Null | N3 Gaussian 2D (small n) | 100, 200, 500 | 400 | FS |
| Null | N4 Cauchy 2D (t1, outliers) | 200, 500 | 400 | FS |
| Null | N5 flat-top 2D (plateau r <= 1, linear fall-off to 1.2) | 200, 500 | 400 | FS |
| Many clusters | M1 3x3 Gaussian grid, spacing 4 sigma, equal | 2700 | 200 | FS = P(K_hat > 9); recovery |
| Many clusters | M2 3x3 grid, spacing 5, sigma .5-1.3, weights 1-5 | 2700 | 200 | FS = P(K_hat > 9); recovery |
| Power | A1 two Gaussians 4 sigma | 200, 500, 2000 | 200 | recovery |
| Power | A5 two Gaussians 3 sigma; H2 rings; H4 imbalance 1:20 | 2000 | 200 | recovery |
| Traps (validity of SCXF/SCMS only) | T1-T5, T7, U1-U3 | 2000 | 200 | FS |

## Decision criteria (frozen)
- **C1 MODECLUS liberal in a cell:** for MC20, one-sided exact binomial test of FS > alpha; Holm over all null-block cells x alpha (30 tests) + the 2 M cells at .05; liberal if adjusted p < .05.
- **C2 SC rule valid in a cell:** Clopper-Pearson upper 95% bound of FS <= alpha + .02.
- **C3 SC wins a null/many cell:** C1 and C2 both hold (for that SC rule).
- **C4 SC wins a power cell:** SC rule recovery > MC20 recovery, exact paired McNemar, Holm over 6 power cells x 3 SC rules (18 tests), adjusted p < .05.
- **C5 journal rule:** count distinct scenarios (N1-N5, M1, M2, A1, A5, H2, H4) where any SC rule wins (C3 or C4) against MC20. >= 2 scenarios: keep Pattern Recognition. 0-1: recommend an applied-statistics journal (e.g. CSDA) and frame the paper as exact guarantee with power comparable to / below MODECLUS.
- **C6 adopt a multi-split rule** (SCXF or SCMS) as the recommended SC-DENS variant if (a) C2 holds in every null cell at both levels and FS upper 95% <= .07 in every trap cell, and (b) mean recovery over the 6 power cells >= SC1 + .05 with no power cell lower than SC1 by more than .05.
- All cells are reported whatever the outcome. MC3 and per-cell recovery in the M block are descriptive.

## Disclosures
- SC1 single-split results for A1, A5, H2, H4 at n = 2000 and the MC20 results in `../REPORT.md` were seen before this was written; the scenarios N1 and the alpha = .10 level were chosen because of the SAS manual's own Table 79.3. The new cells use fresh seeds.
- Code was smoke-tested on seeds 6,900,000-6,900,001 (not reported).
- Compute: B = 20 was fixed for cost, not tuned.
