import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(_ROOT, "prototype", "code"))
from sc_dens import Config, run, tree_path
from scenarios import scenarios
OUT = os.path.join(_ROOT, "paper", "figs") + os.sep
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID = "#191919", "#666666", "#dddddd"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})

# ---- Fig 1: geometry on one A1 sample (frozen config), seed outside all reported ranges
cfg = Config(rho=0.5, lam=1.5, q=0.05, k_rule=0.4, min_size_frac=0.03, core_frac=0.25,
             delta=0.25, delta_lo=0.25, h_mult=1.0, r_mult=3.0)
S = scenarios()["A1_2gauss2d_strong"]
rng = np.random.default_rng(20261213)
X, _ = S["dist"].sample(2000, rng)
r = run(X, cfg, rng, lams=(1.5,))
D, V, grid, c = r["D"], r["V"], r["grid"], r["disc"]["cands"][0]
res = r["res"][1.5][0]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=True, sharey=True)
for ax, P, ttl in [(axs[0], D, "(a) Discovery half $D$: regions fixed"),
                   (axs[1], V, "(b) Validation half $V$: counts")]:
    ax.scatter(P[:, 0], P[:, 1], s=2, c="#b5b5b5", lw=0)
    for cells, col in [(c.A[0], BLUE), (c.A[1], BLUE), (c.S, ORANGE)]:
        for cc in cells:
            x0 = grid.origin + np.array(cc) * grid.h
            ax.add_patch(Rectangle(x0, grid.h, grid.h, fc=col, ec="white", lw=0.4, alpha=0.75))
    ax.set_title(ttl, fontsize=9, color=TXT, loc="left")
    ax.set_aspect("equal"); ax.set_xlim(-3.2, 7.2); ax.set_ylim(-3.6, 3.6)
path = tree_path(r["disc"]["adj"], c.modes[0], c.modes[1])
axs[0].plot(D[path, 0], D[path, 1], color=TXT, lw=1.2)
axs[0].text(-0.3, 2.9, "core $A_1$", color=TXT, ha="center"); axs[0].text(4.3, 2.9, "core $A_2$", color=TXT, ha="center")
axs[0].text(2.0, -3.2, "saddle band $S$", color=TXT, ha="center")
axs[0].annotate("", xy=(0.0, 0.9), xytext=(-0.3, 2.7), arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.6))
axs[0].annotate("", xy=(4.0, 0.9), xytext=(4.3, 2.7), arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.6))
axs[0].annotate("", xy=(2.0, -0.8), xytext=(2.0, -2.9), arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.6))
axs[1].text(2.0, -3.2, f"$p_j$ = {res['p']:.1e},  ratio = {res['ratio_hat']:.2f}", color=TXT, ha="center")
fig.tight_layout(); fig.savefig(OUT + "fig1_geometry.pdf"); plt.close(fig)
print("fig1", res)

# ---- Fig 2: Gamma calibration (draft 0.3: seed-block bootstrap intervals, results/v3/fig2_seedblock_bootstrap.json)
import json as _json
_F = _json.load(open(os.path.join(_ROOT, "results", "v3", "fig2_seedblock_bootstrap.json")))
bins = ["[0,.5)", "[.5,.75)", "[.75,1)", "[1,1.25)", "[1.25,1.5)", "[1.5,2)", "[2,3)", "[3,5)", "≥5"]
cert = np.array([b["cert"] for b in _F]); lo = np.array([b["ci"][0] for b in _F]); hi = np.array([b["ci"][1] for b in _F])
orc = [b["oracle"] for b in _F]
fig, ax = plt.subplots(figsize=(5.0, 2.8))
x = np.arange(len(bins))
ax.errorbar(x, cert, yerr=[cert - lo, hi - cert], fmt="o", ms=5, color=BLUE, ecolor=BLUE, elinewidth=1.2, capsize=0, label="certified (BY)")
ax.plot(x, orc, "s", ms=4, mfc="white", mec=ORANGE, mew=1.4, label="oracle reference (first BY threshold)")
ax.set_xticks(x, bins, fontsize=8); ax.set_ylim(0, 1.04)
ax.set_xlabel(r"$\min_k \Gamma_{jk} / \log(m H_m / q)$"); ax.set_ylabel("certification rate")
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(OUT + "fig2_gamma_calibration.pdf"); plt.close(fig)

# ---- Fig 3: power cells of the pre-registered benchmark (REPORT_v2 / decisions_v2.md)
cells = ["A1 n=200", "A1 n=500", "A1 n=2000", "A5 n=2000", "H2 n=2000", "H4 n=2000"]
SC1 = [.23, .43, .88, 0, .89, .65]; SCXF = [.30, .49, .95, 0, .84, .80]; MC20 = [.63, .99, 1.00, .36, 1.00, .99]
fig, ax = plt.subplots(figsize=(5.4, 2.9))
y = np.arange(len(cells))[::-1]
for i in range(len(cells)):
    lo, hi = min(SC1[i], SCXF[i], MC20[i]), max(SC1[i], SCXF[i], MC20[i])
    ax.plot([lo, hi], [y[i]] * 2, color=GRID, lw=2, zorder=1)
ax.scatter(SC1, y, s=34, color=BLUE, marker="o", zorder=3, label="SC-DENS single split", edgecolor="white", lw=1)
ax.scatter(SCXF, y, s=34, color=AQUA, marker="D", zorder=3, label="SC-DENS cross-fit", edgecolor="white", lw=1)
ax.scatter(MC20, y, s=40, color=ORANGE, marker="s", zorder=3, label="MODECLUS (20 radii, re-impl.)", edgecolor="white", lw=1)
ax.set_yticks(y, cells); ax.set_xlim(-0.03, 1.03); ax.set_xlabel("end-to-end recovery (200 replications)")
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, 1.2), ncol=3)
fig.tight_layout(); fig.savefig(OUT + "fig3_power_prereg.pdf"); plt.close(fig)
