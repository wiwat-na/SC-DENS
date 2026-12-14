"""Held-out scenarios for confirmatory runs (never used to choose the frozen config).
'strong' flags fixed before any confirmatory run."""
import numpy as np
from scipy.special import gammaln
from scipy.stats import gamma as gamma_d
from scenarios import GMM, arc


class Gauss:
    def __init__(self, mu, cov):
        self.mu = np.asarray(mu, float); self.cov = np.asarray(cov, float)
        self.d = len(self.mu); self.L = np.linalg.cholesky(self.cov)
        self.inv = np.linalg.inv(self.cov); self.logdet = np.linalg.slogdet(self.cov)[1]
    def sample(self, n, rng): return self.mu + rng.standard_normal((n, self.d)) @ self.L.T
    def pdf(self, X):
        Z = X - self.mu
        return np.exp(-0.5 * np.einsum("ij,jk,ik->i", Z, self.inv, Z) - 0.5 * (self.d * np.log(2 * np.pi) + self.logdet))


class TComp:
    def __init__(self, mu, scale, nu=3.0):
        self.mu = np.asarray(mu, float); self.s = scale; self.nu = nu; self.d = len(self.mu)
    def sample(self, n, rng):
        g = rng.chisquare(self.nu, n) / self.nu
        return self.mu + self.s * rng.standard_normal((n, self.d)) / np.sqrt(g)[:, None]
    def pdf(self, X):
        d, nu = self.d, self.nu; Z = (X - self.mu) / self.s
        c = gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi) - d * np.log(self.s)
        return np.exp(c - (nu + d) / 2 * np.log1p((Z**2).sum(1) / nu))


class Box:
    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, float); self.hi = np.asarray(hi, float); self.d = len(self.lo)
        self.v = np.prod(self.hi - self.lo)
    def sample(self, n, rng): return self.lo + rng.random((n, self.d)) * (self.hi - self.lo)
    def pdf(self, X): return np.all((X >= self.lo) & (X <= self.hi), axis=1) / self.v


class GammaNormal:
    """x ~ Gamma(shape 2, scale 1), y ~ N(0,1): skewed unimodal."""
    d = 2
    def sample(self, n, rng): return np.c_[rng.gamma(2.0, 1.0, n), rng.standard_normal(n)]
    def pdf(self, X): return gamma_d.pdf(X[:, 0], 2.0) * np.exp(-0.5 * X[:, 1] ** 2) / np.sqrt(2 * np.pi)


class Mix:
    def __init__(self, comps, w, group):
        self.c = comps; self.w = np.asarray(w, float) / np.sum(w); self.group = np.asarray(group)
        self.d = comps[0].d
    def sample(self, n, rng):
        z = rng.choice(len(self.c), size=n, p=self.w)
        X = np.empty((n, self.d))
        for k, comp in enumerate(self.c):
            idx = np.nonzero(z == k)[0]
            if len(idx): X[idx] = comp.sample(len(idx), rng)
        return X, self.group[z]
    def pdf(self, X): return sum(w * c.pdf(X) for c, w in zip(self.c, self.w))


def heldout():
    S = {}
    R = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    C = lambda t: R(t) @ np.diag([2.0**2, 0.4**2]) @ R(t).T
    # alternatives
    S["H1_aniso2d"] = dict(dist=Mix([Gauss([0, 0], C(0.6)), Gauss([2.2, -1.6], C(0.6))], [1, 1], [0, 1]), K=2, kind="alt", strong=True)
    m1, _ = arc((0, 0), 1.0, 0, 2 * np.pi, 40); m2, _ = arc((0, 0), 3.0, 0, 2 * np.pi, 100)
    S["H2_rings2d"] = dict(dist=GMM(np.vstack([m1[:-1], m2[:-1]]), 0.2, np.r_[np.full(39, 0.4 / 39), np.full(99, 0.6 / 99)],
                                    np.r_[np.zeros(39), np.ones(99)].astype(int)), K=2, kind="alt", strong=True)
    S["H3_noisebridge2d"] = dict(dist=Mix([Gauss([0, 0], np.eye(2) * 0.5**2), Gauss([4, 0], np.eye(2) * 0.5**2),
                                           Gauss([2, 0], np.diag([1.0**2, 0.12**2])), Box([-2, -2], [6, 2])],
                                          [0.4, 0.4, 0.05, 0.15], [0, 1, 0, -1]), K=2, kind="alt", strong=True)
    S["H4_imbal20_2d"] = dict(dist=GMM([[0, 0], [5, 0]], [1.0, 0.6], [20, 1], [0, 1]), K=2, kind="alt", strong=True)
    S["H5_t3mix2d"] = dict(dist=Mix([TComp([0, 0], 0.7), TComp([5, 0], 0.7)], [1, 1], [0, 1]), K=2, kind="alt", strong=True)
    # traps (K = 1)
    S["U1_aniso_gauss2d"] = dict(dist=Mix([Gauss([0, 0], C(0.3))], [1], [0]), K=1, kind="trap")
    S["U2_gauss_bg2d"] = dict(dist=Mix([Gauss([0, 0], np.eye(2)), Box([-4, -4], [4, 4])], [0.8, 0.2], [0, -1]), K=1, kind="trap")
    S["U3_skew2d"] = dict(dist=Mix([GammaNormal()], [1], [0]), K=1, kind="trap")
    S["U4_t3_3d"] = dict(dist=Mix([TComp([0, 0, 0], 1.0)], [1], [0]), K=1, kind="trap")
    return S
