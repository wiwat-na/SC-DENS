"""Smoke test: re-run a few replications of the draft-0.4 re-runs and compare with results/v4 (exact match of
counts and p-value inputs). Run from the repository root with PYTHONPATH set as in README.md."""
import json, os, sys, gzip
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments", "v4", "code"))
import calib_v4, e4_v4, exp_v3 as X
ok = True
ref = {json.loads(l)["seed"]: json.loads(l) for l in open(os.path.join(ROOT, "results/v4/calib_v4.jsonl"))}
for s in X.E12_SCEN:
    for r in (0, 1):
        new = calib_v4.one((s, r)); old = ref[new["seed"]]
        same = new["m"] == old["m"] and [c.get("U") for c in new["cands"]] == [c.get("U") for c in old["cands"]] \
            and [c.get("W") for c in new["cands"]] == [c.get("W") for c in old["cands"]]
        ok &= same; print(("OK   " if same else "DIFF ") + f"calib {s} rep {r}")
ref = {json.loads(l)["seed"]: json.loads(l) for l in open(os.path.join(ROOT, "results/v4/e4_v4.jsonl"))}
for ci, _ in X.E4_CELLS:
    new = e4_v4.one((ci, 0)); old = ref[new["seed"]]
    same = all(new[m]["K"] == old[m]["K"] and abs(new[m]["own"]["ari_fg"] - old[m]["own"]["ari_fg"]) < 1e-9 for m in ("SC1", "SCXF", "MC20"))
    ok &= same; print(("OK   " if same else "DIFF ") + f"e4 cell {ci} rep 0")
sys.exit(0 if ok else 1)
