"""Gaia DR3 case study: h and chi Persei (NGC 869 / NGC 884), d = 2 sky positions.

Decisions fixed BEFORE looking at the data (written 2026-12-11):
  input     : CSV from the ADQL query in REPORT (cone r = 1 deg at RA 35.15, Dec 57.14, G < 18)
  quality   : ruwe < 1.4, non-null parallax / pm
  members   : kinematic pre-filter only (no positions used):
              |pm - (-0.66, -1.08)| < 0.5 mas/yr  and  |parallax - 0.40| < 3 * sqrt(parallax_error^2 + 0.02^2)
              (pm/parallax of the double cluster; both clusters share them, so the filter does not
              separate them)
  coords    : gnomonic projection about the field centre, degrees (xi, eta); d = 2
  method    : SC-DENS frozen config v1.3 (lambda 1.5, BY q .05), split seed 20261211 (primary),
              plus 200 further split seeds for split-to-split stability
  expected  : one certified split whose two sides contain NGC 869 (34.74, 57.13) and NGC 884 (35.58, 57.14)
  control   : stars that FAIL the kinematic filter, subsampled to the same n: field population.
              Any certified split there is a density structure (extinction, crowding, scan-law
              completeness), not a star cluster; this is a stated limitation, not a failure of validity.
  baselines : MODECLUS, HDBSCAN on the same filtered set.
Usage: python gaia_case.py gaia.csv OUTDIR
"""
import json, os, sys
import numpy as np
import pandas as pd

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(_ROOT, "prototype", "code"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sc_dens import Config, by_reject, final_partition, run
import baselines as B

FROZEN = json.load(open(os.path.join(_ROOT, "prototype", "frozen_config_v1.3.json")))["config"]
CFG = Config(**FROZEN)
RA0, DEC0 = 35.15, 57.14
NGC869, NGC884 = (34.74, 57.13), (35.58, 57.14)
PM0, PLX0 = np.array([-0.66, -1.08]), 0.40


def gnomonic(ra, dec, ra0=RA0, dec0=DEC0):
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c
    return np.degrees(np.c_[xi, eta])


def scdens(X, seed):
    out = run(X, CFG, np.random.default_rng(seed), lams=(CFG.lam,))
    cands = out["disc"]["cands"]
    res = out["res"][CFG.lam]
    p = [r["p"] for r in res]
    rej = by_reject(p, CFG.q) if p else np.zeros(0, bool)
    groups = final_partition(cands, rej)
    return out, cands, res, rej, groups


def side_of(groups, D, pt):
    """index of the group whose D points are nearest to pt (sky deg in projected coords)"""
    best = None
    for gi, g in enumerate(groups):
        dmin = np.min(np.linalg.norm(D[g] - pt, axis=1))
        if best is None or dmin < best[1]:
            best = (gi, dmin)
    return best


def analyse(X, tag, outdir, seeds=200, primary=20261211):
    rep = {"tag": tag, "n": int(len(X))}
    out, cands, res, rej, groups = scdens(X, primary)
    D = out["D"]
    p869, p884 = gnomonic(*NGC869)[0], gnomonic(*NGC884)[0]
    rep["primary"] = dict(
        m=len(cands), certified=int(rej.sum()), n_groups=len(groups),
        cands=[dict(level=c.level, sizes=[len(x) for x in c.child_pts], p=r["p"], ratio_hat=r["ratio_hat"],
                    nA=[r["nA1"], r["nA2"]], nS=r["nS"], cert=bool(k)) for c, r, k in zip(cands, res, rej)],
        group_sizes=[len(g) for g in groups],
        ngc869_group=side_of(groups, D, p869) if groups else None,
        ngc884_group=side_of(groups, D, p884) if groups else None)
    ks, sep = [], []
    for s in range(seeds):
        o, c, r_, rj, g = scdens(X, 10_000 + s)
        ks.append(len(g))
        if len(g) >= 2:
            a, b = side_of(g, o["D"], p869)[0], side_of(g, o["D"], p884)[0]
            sep.append(a != b)
        else:
            sep.append(False)
    rep["splits"] = dict(seeds=seeds, K_hist={int(k): int(v) for k, v in zip(*np.unique(ks, return_counts=True))},
                         frac_869_884_separated=float(np.mean(sep)))
    for nm, f in {"modeclus": B.modeclus, "hdbscan": B.hdbscan}.items():
        lab = f(X)
        K = len(np.unique(lab[lab >= 0]))
        gl = [np.nonzero(lab == k)[0] for k in np.unique(lab[lab >= 0])]
        rep[nm] = dict(K=K, sizes=[len(g) for g in gl], noise=float(np.mean(lab < 0)),
                       sep_869_884=(side_of(gl, X, p869)[0] != side_of(gl, X, p884)[0]) if K >= 2 else False)
    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(X[:, 0], X[:, 1], s=1, c="#bbbbbb", lw=0)
    cols = ["#1f6fb4", "#d1495b", "#2a9d8f", "#e9a03b", "#6c4ab6", "#555555"]
    for gi, g in enumerate(groups):
        ax.scatter(D[g, 0], D[g, 1], s=2, c=cols[gi % len(cols)], lw=0, label=f"group {gi + 1} (n_D={len(g)})")
    for c, k in zip(cands, rej):
        if k:
            ss = np.array(list(c.S)) if c.S else None
            if ss is not None:
                ctr = out["grid"].centre(ss)
                ax.scatter(ctr[:, 0], ctr[:, 1], s=6, marker="s", c="k", alpha=.35, lw=0)
    ax.plot(*p869, "k+", ms=12); ax.plot(*p884, "kx", ms=10)
    ax.set_xlabel("xi (deg)"); ax.set_ylabel("eta (deg)"); ax.invert_xaxis(); ax.set_aspect("equal")
    ax.set_title(f"SC-DENS, {tag}: {len(groups)} group(s), {int(rej.sum())} certified split(s)")
    if groups:
        ax.legend(loc="lower left", fontsize=7, markerscale=4)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"gaia_{tag}.png"), dpi=150); plt.close(fig)
    return rep


def main(csv, outdir):
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(csv)
    df.columns = [c.lower() for c in df.columns]
    n0 = len(df)
    df = df.dropna(subset=["ra", "dec", "parallax", "parallax_error", "pmra", "pmdec"])
    if "ruwe" in df:
        df = df[df["ruwe"] < 1.4]
    n_q = len(df)
    pm = df[["pmra", "pmdec"]].to_numpy()
    kin = (np.linalg.norm(pm - PM0, axis=1) < 0.5) & \
          (np.abs(df["parallax"] - PLX0) < 3 * np.sqrt(df["parallax_error"] ** 2 + 0.02 ** 2))
    X = gnomonic(df["ra"].to_numpy(), df["dec"].to_numpy())
    Xm, Xf = X[kin.to_numpy()], X[~kin.to_numpy()]
    rng = np.random.default_rng(7)
    Xf = Xf[rng.choice(len(Xf), size=min(len(Xf), len(Xm)), replace=False)]
    rep = dict(n_rows=n0, n_quality=n_q, n_kinematic=int(kin.sum()), n_control=int(len(Xf)))
    rep["members"] = analyse(Xm, "kinematic", outdir)
    rep["control"] = analyse(Xf, "field_control", outdir)
    json.dump(rep, open(os.path.join(outdir, "gaia_result.json"), "w"), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
