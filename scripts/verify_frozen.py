"""Check the files of this repository against the SHA-256 hashes recorded when the
benchmark-v2 pre-registration was frozen (experiments/v2/FROZEN.sha256, 12 Dec 2026).

The only edits made for publication are the hard-coded absolute paths of the original
workspace, replaced by repository-relative paths. This script undoes exactly those edits
in memory before hashing, so a match shows that nothing else changed.
Usage: python scripts/verify_frozen.py"""
import hashlib, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OLD = "/mnt/project-files/sc-dens-prototype"

# frozen name -> repository path
MAP = {
    "PREREG_v2.md": "experiments/v2/PREREG_v2.md",
    "code/bench_v2.py": "experiments/v2/code/bench_v2.py",
    "code/multisplit.py": "experiments/v2/code/multisplit.py",
    "code/scen_v2.py": "experiments/v2/code/scen_v2.py",
    "../code/baselines.py": "experiments/code/baselines.py",
    "../code/bench.py": "experiments/code/bench.py",
    OLD + "/code/sc_dens.py": "prototype/code/sc_dens.py",
    OLD + "/frozen_config_v1.3.json": "prototype/frozen_config_v1.3.json",
}
# exact publication edits: repository text -> original text
UNDO = {
    "experiments/code/bench.py": [
        ('_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")\n'
         'sys.path.insert(0, os.path.join(_ROOT, "prototype", "code"))',
         f'sys.path.insert(0, "{OLD}/code")'),
        ('open(os.path.join(_ROOT, "prototype", "frozen_config_v1.3.json"))',
         f'open("{OLD}/frozen_config_v1.3.json")')],
    "experiments/v2/code/multisplit.py": [
        ('open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), '
         '"..", "..", "..", "prototype", "frozen_config_v1.3.json"))',
         f'open("{OLD}/frozen_config_v1.3.json")')],
}

ok = True
for line in open(os.path.join(ROOT, "experiments/v2/FROZEN.sha256")):
    parts = line.split()
    if len(parts) != 2 or len(parts[0]) != 64:
        continue
    h, name = parts
    rel = MAP[name]
    data = open(os.path.join(ROOT, rel), "rb").read()
    for new, old in UNDO.get(rel, []):
        assert data.count(new.encode()) == 1, (rel, new)
        data = data.replace(new.encode(), old.encode())
    good = hashlib.sha256(data).hexdigest() == h
    ok &= good
    print(("OK      " if good else "CHANGED ") + rel)
sys.exit(0 if ok else 1)
