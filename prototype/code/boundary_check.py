"""Boundary-null calibration: test each frozen candidate at lambda_j = its own true ratio
(the least-favourable point of H0_j). Super-uniform p-values => P(p<=a) <= a."""
import json, sys
import numpy as np
from scipy.stats import binom
from sc_dens import Config, run
from scenarios import scenarios as _base
from heldout import heldout

def scenarios():
    return _base() | heldout()
from truth import cell_probs

def main(name, reps, seed0, over):
    sc = scenarios()[name]; dist = sc["dist"]; ps = []
    cfg = Config(**over)
    for r in range(reps):
        rng = np.random.default_rng(seed0 + r)
        X, _ = dist.sample(2000, rng)
        out = run(X, cfg, rng, lams=(1.5,))
        g = out["grid"]; vol = g.h ** g.d; cache = {}
        cnt = {}
        for c in map(tuple, g.cell(out["V"])): cnt[c] = cnt.get(c, 0) + 1
        for c in out["disc"]["cands"]:
            if not c.S or not c.A[0] or not c.A[1]: continue
            dS = cell_probs(dist, g, c.S, cache) / (len(c.S) * vol)
            W = sum(cnt.get(x, 0) for x in c.S); s = len(c.S) * vol
            for A in c.A:   # each sub-null tested at its own boundary
                lamk = cell_probs(dist, g, A, cache) / (len(A) * vol) / dS
                U = sum(cnt.get(x, 0) for x in A); a = len(A) * vol; M = U + W
                if M == 0: continue
                th0 = lamk * a / (lamk * a + s)
                ps.append(float(binom.sf(U - 1, M, th0)))
    ps = np.array(ps)
    return {a: float((ps <= a).mean()) for a in (0.01, 0.05, 0.10)} | {"n_p": len(ps)}

if __name__ == "__main__":
    over = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    print(sys.argv[1], json.dumps(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), over)))
