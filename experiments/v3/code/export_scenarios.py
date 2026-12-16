"""Write a machine-readable table of every simulation scenario (generator class and all parameters).
Usage: python export_scenarios.py OUT.json"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2", "code"), os.path.join(ROOT, "experiments", "code"),
                os.path.join(ROOT, "prototype", "code")]
import numpy as np
import pilot, scen_v2

def enc(o, depth=0):
    if isinstance(o, np.ndarray): return np.round(o, 10).tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, (int, float, str, bool)) or o is None: return o
    if isinstance(o, (list, tuple)): return [enc(x, depth + 1) for x in o]
    if isinstance(o, dict): return {k: enc(v, depth + 1) for k, v in o.items()}
    if hasattr(o, "__dict__") and depth < 6:
        return {"class": type(o).__name__, **{k: enc(v, depth + 1) for k, v in vars(o).items() if not k.startswith("_")}}
    return repr(o)

S = {}
for k, v in (pilot.scenarios() | scen_v2.scen()).items():
    S[k] = {"K": v["K"], "kind": v.get("kind", v.get("block")), "dist": enc(v["dist"])}
json.dump(S, open(sys.argv[1], "w"), indent=1)
print(len(S), "scenarios")
