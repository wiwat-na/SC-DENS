# Hash records for v4
- `FROZEN_initial.sha256`: `PREREG_v4.md` (first version) and `code/calib_v4.py`, hashed on 16 Dec 2026 before the calibration run.
- `FROZEN.sha256`: `code/calib_v4.py`, `code/e4_v4.py` and `PREREG_v4.md` with the E4 addendum, hashed before the E4 run.
  The first PREREG hash therefore no longer matches the current file; the addendum only appends a section.
- Analysis scripts (`analyze_v4.py`, `analyze_e4_v4.py`) are not hashed; they only summarise the raw JSONL.
- Check: the SHA-256 of `PREREG_v4.md` up to (not including) the line `## Addendum` equals the hash in `FROZEN_initial.sha256`.
