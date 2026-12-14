"""Fig. gaia: journal-style redraw of the Gaia DR3 h & chi Persei case study (primary seed only).
Reuses the exact pipeline of experiments/code/gaia_case.py; checks results against gaia_result.json."""
import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(_ROOT, "experiments", "code"))
import gaia_case as G
OUT = os.path.join(_ROOT, "paper", "figs") + os.sep
os.makedirs(OUT, exist_ok=True)
RES = os.path.join(_ROOT, "results", "gaia") + os.sep
# Gaia DR3 CSV from experiments/gaia/fetch_gaia.sh (or query.adql); path may be given as argument
CSV = sys.argv[1] if len(sys.argv) > 1 else RES + "gaia_dr3_hchiper.csv"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_csv(CSV); df.columns = [c.lower() for c in df.columns]
df = df.dropna(subset=["ra", "dec", "parallax", "parallax_error", "pmra", "pmdec"])
if "ruwe" in df: df = df[df["ruwe"] < 1.4]
pm = df[["pmra", "pmdec"]].to_numpy()
kin = ((np.linalg.norm(pm - G.PM0, axis=1) < 0.5) &
       (np.abs(df["parallax"] - G.PLX0) < 3 * np.sqrt(df["parallax_error"] ** 2 + 0.02 ** 2))).to_numpy()
X = G.gnomonic(df["ra"].to_numpy(), df["dec"].to_numpy())
Xm, Xf = X[kin], X[~kin]
rng = np.random.default_rng(7)
Xf = Xf[rng.choice(len(Xf), size=min(len(Xf), len(Xm)), replace=False)]
ref = json.load(open(RES + "gaia_result.json"))
p869, p884 = G.gnomonic(*G.NGC869)[0], G.gnomonic(*G.NGC884)[0]

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.7), sharex=True, sharey=True)
for ax, Xs, key, ttl in [(axs[0], Xm, "members", "(a) Kinematic sample"), (axs[1], Xf, "control", "(b) Field control")]:
    out, cands, res, rej, groups = G.scdens(Xs, 20261211)
    prim = ref[key]["primary"]
    assert int(rej.sum()) == prim["certified"] and [len(g) for g in groups] == prim["group_sizes"], key
    D = out["D"]
    ax.scatter(Xs[:, 0], Xs[:, 1], s=1.2, c="#c4c4c4", lw=0, rasterized=True)
    for gi, g in enumerate(groups if len(groups) > 1 else []):
        ax.scatter(D[g, 0], D[g, 1], s=1.6, c=[BLUE, ORANGE, AQUA][gi % 3], lw=0, rasterized=True,
                   label=f"group {gi + 1} ($n_D$ = {len(g)})")
    for c, k in zip(cands, rej):
        if k and c.S:
            ctr = out["grid"].centre(np.array(list(c.S)))
            ax.scatter(ctr[:, 0], ctr[:, 1], s=7, marker="s", facecolors="none", edgecolors=TXT, lw=0.5,
                       label="saddle band $S$")
    ax.plot(*p869, "+", color=TXT, ms=9, mew=1.2); ax.plot(*p884, "x", color=TXT, ms=7, mew=1.2)
    ax.text(p869[0], p869[1] - 0.30, "NGC 869", color=TXT, fontsize=8, ha="center", va="top")
    ax.text(p884[0], p884[1] - 0.30, "NGC 884", color=TXT, fontsize=8, ha="center", va="top")
    ax.set_title(f"{ttl}, $n$ = {len(Xs)}: {"no" if rej.sum() == 0 else int(rej.sum())} certified split{"" if rej.sum() == 1 else "s"}", fontsize=9, color=TXT, loc="left")
    ax.set_xlabel(r"$\xi$ (deg)"); ax.set_aspect("equal")
    if len(groups) > 1: ax.legend(loc="lower left", fontsize=7, markerscale=3, frameon=False)
axs[0].set_ylabel(r"$\eta$ (deg)"); axs[0].invert_xaxis()
fig.tight_layout(); fig.savefig(OUT + "fig4_gaia.pdf", dpi=300); plt.close(fig)
print("ok", ref["members"]["primary"]["group_sizes"], ref["control"]["primary"]["group_sizes"])
