"""Scenarios for the pre-registered benchmark v2 (PREREG_v2.md). Densities not needed (outcomes use K_hat)."""
import numpy as np
from scenarios import GMM, StudentT
from heldout import Box
import pilot


class FlatTop:
    """2D plateau: constant on the unit disc, linear fall-off to 0 at r = 1.2 (unimodal, flat top)."""
    d = 2
    def sample(self, n, rng):
        out = []
        while sum(len(o) for o in out) < n:
            r = 1.2 * np.sqrt(rng.random(4 * n)); t = 2 * np.pi * rng.random(4 * n)
            acc = rng.random(4 * n) < np.where(r <= 1, 1.0, (1.2 - r) / 0.2)
            out.append(np.c_[r * np.cos(t), r * np.sin(t)][acc])
        return np.vstack(out)[:n], np.zeros(n, int)


def grid9(spacing, sig, w):
    mu = np.array([[i * spacing, j * spacing] for i in range(3) for j in range(3)], float)
    return GMM(mu, sig, w, np.arange(9))


def scen():
    base = pilot.scenarios()
    S = {
        "N1_uniform1d": dict(dist=Box([0.0], [1.0]), K=1, block="null"),
        "N2_uniform2d": dict(dist=Box([0.0, 0.0], [1.0, 1.0]), K=1, block="null"),
        "N3_gauss2d": dict(dist=GMM([[0, 0]], 1.0, [1]), K=1, block="null"),
        "N4_cauchy2d": dict(dist=StudentT(2, 1.0), K=1, block="null"),
        "N5_flattop2d": dict(dist=FlatTop(), K=1, block="null"),
        "M1_grid9_equal": dict(dist=grid9(4.0, 1.0, np.ones(9)), K=9, block="many"),
        "M2_grid9_unequal": dict(dist=grid9(5.0, np.array([.5, .7, .9, 1.1, 1.3, .6, .8, 1.0, 1.2]),
                                           np.array([1, 2, 3, 4, 5, 2, 3, 4, 1.0])), K=9, block="many"),
    }
    for k in ["A1_2gauss2d_strong", "A5_2gauss2d_moderate", "H2_rings2d", "H4_imbal20_2d"]:
        S[k] = dict(dist=base[k]["dist"], K=base[k]["K"], block="power")
    for k in ["T1_gauss2d", "T2_uniform2d", "T3_t3_2d", "T4_gradient2d", "T5_crescent2d", "T7_densebridge2d",
              "U1_aniso_gauss2d", "U2_gauss_bg2d", "U3_skew2d"]:
        S[k] = dict(dist=base[k]["dist"], K=1, block="trap")
    return S


def draw(dist, n, rng):
    r = dist.sample(n, rng)
    return r if isinstance(r, tuple) else (r, np.zeros(n, int))
