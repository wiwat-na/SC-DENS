# PROC MODECLUS (SAS) vs our MODECLUS: full comparison (2026-12-13)

All 9 cells received (U1D n50/n200/n1000 at alpha .05 and .10; A1_n500, H4_n2000, T7_n2000 at .05). SAS release: SAS 9.4 TS1M9, Linux x64 (SAS OnDemand for Academics), SYSVLONG 9.04.01M9P060525, SYSSCP LIN X64 (sas_out/sas_version.csv). Some outclus files were truncated in the rar uploads; they are not used (comparison uses outsum, which is complete).

| cell | alpha | SAS method | reps | result (max over 20 radii) | agreement per (rep, radius) | agreement of max K |
|---|---|---|---|---|---|---|
| A1_n500 | 0.05 | METHOD=1 | 100 | K>=2 SAS 0.98 vs ours 1.00; K==2 SAS 0.98 vs ours 1.00 | 0.897 | 0.980 |
| A1_n500 | 0.05 | METHOD=2 | 100 | K>=2 SAS 0.99 vs ours 1.00; K==2 SAS 0.99 vs ours 1.00 | 0.985 | 0.990 |
| H4_n2000 | 0.05 | METHOD=1 | 50 | K>=2 SAS 0.98 vs ours 0.98; K==2 SAS 0.98 vs ours 0.98 | 0.902 | 1.000 |
| H4_n2000 | 0.05 | METHOD=2 | 50 | K>=2 SAS 0.98 vs ours 0.98; K==2 SAS 0.98 vs ours 0.98 | 0.993 | 1.000 |
| T7_n2000 | 0.05 | METHOD=1 | 50 | K>=2 SAS 0.54 vs ours 0.28; K==2 SAS 0.54 vs ours 0.28 | 0.971 | 0.740 |
| T7_n2000 | 0.05 | METHOD=2 | 50 | K>=2 SAS 0.26 vs ours 0.28; K==2 SAS 0.26 vs ours 0.28 | 0.998 | 0.980 |
| U1D_n1000 | 0.05 | METHOD=1 | 100 | FS SAS 0.020 [up95 0.070] vs ours 0.010 | 0.999 | 0.990 |
| U1D_n1000 | 0.05 | METHOD=2 | 100 | FS SAS 0.010 [up95 0.054] vs ours 0.010 | 1.000 | 1.000 |
| U1D_n1000 | 0.1 | METHOD=1 | 100 | FS SAS 0.070 [up95 0.139] vs ours 0.060 | 0.996 | 0.950 |
| U1D_n1000 | 0.1 | METHOD=2 | 100 | FS SAS 0.060 [up95 0.126] vs ours 0.060 | 1.000 | 1.000 |
| U1D_n200 | 0.05 | METHOD=1 | 100 | FS SAS 0.000 [up95 0.036] vs ours 0.000 | 1.000 | 1.000 |
| U1D_n200 | 0.05 | METHOD=2 | 100 | FS SAS 0.000 [up95 0.036] vs ours 0.000 | 1.000 | 1.000 |
| U1D_n200 | 0.1 | METHOD=1 | 100 | FS SAS 0.030 [up95 0.085] vs ours 0.030 | 0.999 | 0.980 |
| U1D_n200 | 0.1 | METHOD=2 | 100 | FS SAS 0.020 [up95 0.070] vs ours 0.030 | 1.000 | 0.990 |
| U1D_n50 | 0.05 | METHOD=1 | 100 | FS SAS 0.020 [up95 0.070] vs ours 0.020 | 1.000 | 1.000 |
| U1D_n50 | 0.05 | METHOD=2 | 100 | FS SAS 0.020 [up95 0.070] vs ours 0.020 | 1.000 | 1.000 |
| U1D_n50 | 0.1 | METHOD=1 | 100 | FS SAS 0.050 [up95 0.113] vs ours 0.090 | 0.998 | 0.960 |
| U1D_n50 | 0.1 | METHOD=2 | 100 | FS SAS 0.060 [up95 0.126] vs ours 0.090 | 0.998 | 0.970 |

FS = share of reps with >=1 false cluster; K>=2 = share of reps where max over 20 radii finds >=2 clusters.

Findings
- U1D (null): per (rep, radius) agreement >=99.6%; all SAS FS below alpha; ours differs by <=4 reps of 100. MODECLUS is not liberal in 1D uniform, confirmed in real SAS.
- A1_n500 (power): SAS .98 (M1) / .99 (M2) vs ours 1.00; SC-DENS in v2 .49.
- H4_n2000 (power, imbalance 1:20): SAS .98 / .98 vs ours .98.
- T7_n2000 (dense-bridge trap; density is bimodal but the valley ratio is below lambda = 1.5, so under the SC-DENS estimand K>=2 is a false split): SAS METHOD=2 .26 vs ours .28 (main bench, 200 reps: .34); SAS METHOD=1 .54. SC-DENS 0. So the trap result holds in real SAS and is worse for METHOD=1. This is an estimand difference (MODECLUS tests any mode; SC-DENS requires a valley of depth lambda), not a validity failure of MODECLUS under its own null.
- Our implementation tracks METHOD=2 (per-radius agreement 98.5-99.8% in 2D); METHOD=1 differs at mid radii.
