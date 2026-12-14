"""Synthetic scenarios with closed-form densities (needed to decide the true H0 status)."""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln


class GMM:
    """Isotropic Gaussian mixture; `group` maps components to true clusters."""

    def __init__(self, means, sigmas, weights, group=None):
        self.mu = np.atleast_2d(np.asarray(means, float))
        self.K, self.d = self.mu.shape
        self.sig = np.broadcast_to(np.asarray(sigmas, float), (self.K,)).copy()
        w = np.asarray(weights, float)
        self.w = w / w.sum()
        self.group = np.zeros(self.K, int) if group is None else np.asarray(group)

    def sample(self, n, rng):
        z = rng.choice(self.K, size=n, p=self.w)
        X = self.mu[z] + rng.standard_normal((n, self.d)) * self.sig[z, None]
        return X, self.group[z]

    def pdf(self, X):
        out = np.zeros(len(X))
        for m, s, w in zip(self.mu, self.sig, self.w):
            r2 = ((X - m) ** 2).sum(1) / s**2
            out += w * np.exp(-0.5 * r2) / ((2 * np.pi) ** (self.d / 2) * s**self.d)
        return out


class UniformBox:
    def __init__(self, d):
        self.d = d

    def sample(self, n, rng):
        return rng.random((n, self.d)), np.zeros(n, int)

    def pdf(self, X):
        return np.all((X >= 0) & (X <= 1), axis=1).astype(float)


class StudentT:
    def __init__(self, d, df=3.0):
        self.d, self.nu = d, df

    def sample(self, n, rng):
        g = rng.chisquare(self.nu, n) / self.nu
        return rng.standard_normal((n, self.d)) / np.sqrt(g)[:, None], np.zeros(n, int)

    def pdf(self, X):
        d, nu = self.d, self.nu
        c = gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi)
        return np.exp(c - (nu + d) / 2 * np.log1p((X**2).sum(1) / nu))


class Gradient:
    """f(x, y) = (1 + 3x) / 2.5 on the unit square: monotone, no mode inside."""
    d = 2

    def sample(self, n, rng):
        u = rng.random(n)
        x = (-1 + np.sqrt(1 + 15 * u)) / 3      # inverse CDF of (x + 1.5x^2)/2.5
        return np.c_[x, rng.random(n)], np.zeros(n, int)

    def pdf(self, X):
        ins = np.all((X >= 0) & (X <= 1), axis=1)
        return ins * (1 + 3 * X[:, 0]) / 2.5


def arc(c, R, t0, t1, m):
    t = np.linspace(t0, t1, m)
    return np.c_[c[0] + R * np.cos(t), c[1] + R * np.sin(t)], t


def scenarios():
    S = {}
    # ---- unimodal / no-structure (semantic traps and FDR nulls); K_true = 1
    S["T1_gauss2d"] = dict(dist=GMM([[0, 0]], 1.0, [1]), K=1, kind="trap")
    S["T2_uniform2d"] = dict(dist=UniformBox(2), K=1, kind="trap")
    S["T3_t3_2d"] = dict(dist=StudentT(2, 3.0), K=1, kind="trap")
    S["T4_gradient2d"] = dict(dist=Gradient(), K=1, kind="trap")
    m, t = arc((0, 0), 1.0, 0.0, np.pi, 41)
    w = np.exp(-((t - np.pi / 2) / 0.9) ** 2)
    S["T5_crescent2d"] = dict(dist=GMM(m, 0.18, w), K=1, kind="trap")
    S["T6_gauss3d"] = dict(dist=GMM([[0, 0, 0]], 1.0, [1]), K=1, kind="trap")
    # dumbbell: two blobs joined by a dense bridge (peak/saddle ~1.25 < lambda) and a
    # sparse alternative arc. A single-path saddle along the arc would certify; the
    # max-bottleneck saddle should not.
    blobs = [[-1.5, 0], [1.5, 0]]
    br = np.c_[np.linspace(-1.2, 1.2, 25), np.zeros(25)]
    arcm, _ = arc((0, 0), 1.5, np.pi * 1.1, np.pi * 1.9, 30)
    means = np.vstack([blobs, br, arcm])
    sig = np.r_[[0.45, 0.45], np.full(25, 0.3), np.full(30, 0.2)]
    wts = np.r_[[0.3, 0.3], np.full(25, 0.045 * 13 / 25), np.full(30, 0.00135)]
    S["T7_densebridge2d"] = dict(dist=GMM(means, sig, wts), K=1, kind="trap")
    # ---- alternatives
    S["A1_2gauss2d_strong"] = dict(dist=GMM([[0, 0], [4, 0]], 1.0, [1, 1], [0, 1]), K=2, kind="alt", strong=True)
    m1, _ = arc((0, 0), 1.0, 0, np.pi, 30)
    m2, _ = arc((1, 0.5), 1.0, np.pi, 2 * np.pi, 30)
    S["A2_moons2d"] = dict(dist=GMM(np.vstack([m1, m2]), 0.1, np.ones(60), np.r_[np.zeros(30), np.ones(30)].astype(int)),
                           K=2, kind="alt", strong=True)
    S["A3_3gauss2d_imbal"] = dict(dist=GMM([[0, 0], [4.5, 0], [2.25, 3.9]], [1.0, 0.7, 0.5], [0.6, 0.3, 0.1], [0, 1, 2]),
                                  K=3, kind="alt", strong=True)
    S["A4_2gauss3d_strong"] = dict(dist=GMM([[0, 0, 0], [4, 0, 0]], 1.0, [1, 1], [0, 1]), K=2, kind="alt", strong=True)
    S["A5_2gauss2d_moderate"] = dict(dist=GMM([[0, 0], [3.0, 0]], 1.0, [1, 1], [0, 1]), K=2, kind="alt", strong=False)
    S["A6_2gauss5d"] = dict(dist=GMM([np.zeros(5), np.r_[5.0, np.zeros(4)]], 1.0, [1, 1], [0, 1]), K=2, kind="alt", strong=False)
    return S
