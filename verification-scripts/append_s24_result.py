F = """### F-026 — Amendment H (§24) result: with the learning rate of `D` and `B` bracketed, the teacher is no longer established on FD003 with the cycle number (I2; validation only)
- **Run:** `ashdev07/rulkd-fd003lr-1` v1 (Tesla T4), "115 passed", "restored 474 result files", "done: 31 new runs in 13.3 min"; no run reached the 200-epoch cap; none diverged. Checks: verification §8.25.
- **Ladder (seeds 0–2 with the cycle number):** `D` 5e-3 10.928 → 1e-2 10.912 (accepted) → 2e-2 10.697 (accepted) → 3e-2 10.864 (refused); `B` 5e-3 11.645 → 1e-2 11.596 (accepted) → 2e-2 11.754 (refused). Both learning rates are now bracketed (neither at the end of the continuation).
- **Seeds 6–10 with the cycle number at the new settings:** `D` 10.256 (sd 0.515) → **10.066 (sd 0.787)**; `B` 11.001 → 10.828.
- **§24.3 decision:** `T` 9.530 (0.390) against `S*` = `D` 10.066 (0.787): lead **0.536**, margin max(0.3, 0.787) = **0.787**, `T` wins **4/5** → **I2, not established**. Both parts of the margin moved: the lead fell from 0.726 to 0.536 and `D`'s sd rose from 0.515 to 0.787.
- **`T`'s lead over every student:** `D` +0.536 (4/5), `A` +0.819 (5/5), `B` +1.298 (5/5), `C` +2.347 (5/5). `T` has the lowest mean of all five models; by the §19.5 rule its lead over `D` is not large enough to count as established.
- **Meaning, within what was tested:** F-025's H1 does not survive the check fixed in §24 before the run: once the best age-given student's learning rate is bracketed, the teacher is not better than it by the §19.5 margin. Across §19–§24 and three subsets, no comparison under its pre-set rule has established a teacher better than its best student. Still not tested: re-tuning every setting of every model with the cycle number (§24.6), more seeds, test accuracy.
"""
V = """### 8.25 Kaggle run `ashdev07/rulkd-fd003lr-1` v1 (Amendment H, 31 GPU runs) — download and checks (2026-10-25, validation only)

| Check | Result |
|---|---|
| Kernel log | "restored 474 result files from earlier versions"; Tesla T4; "115 passed in 86.02s"; scope `D`, `B`; frozen file written; "done: 31 new runs in 13.3 min"; no traceback ✓ |
| Download | first attempt (full output, background) stopped by Claude Code for low memory after 21 files (none of them a results file); not restarted until Yash's "continue". Partial folder deleted; then, in the foreground, every file except `.pt` (`--file-pattern '^(?!.*\\.pt$).*'`, 324 files) and the `.pt` of exactly the 31 planned runs (pattern built from the downloaded frozen file); the other `.pt` are §23 checkpoints already in `results/` ✓ |
| Sources (`scratchpad/verify_fd003_lr_download.py`) | 22 files: identical, except `grid.py` and `report.py` (line endings only) and `rulkd/__init__.py` (the notebook writes `# empty module`) ✓ |
| Frozen file and runs | `configs_frozen_fd003_lr.json` loads through `fd003_lr.load_lr` (hash, start = §23 settings of the scope, ladder, budget 200 / 20); planned 31 = new on Kaggle 31; names re-derived from cfg; all cuda, FD003, cycle number, models `D`/`B` only, `.pt` present; 0 at the cap; 0 diverged ✓ |
| Restored §23 files | 241 also in `results/`: run JSONs and frozen files byte-identical; the 4 §23 report files equal modulo CRLF (local copies rebuilt on Windows, §8.23) ✓ |
| Independent re-derivation (`scratchpad/check_fd003_lr_independent.py`, no `rulkd` import, §23 runs from `results/`) | scope `D`, `B`; start = §23 settings; all 5 ladder steps and both chosen settings equal the frozen file; 31 new, 0 missing, 0 unplanned, 0 budget problems; decision (`S*` `D`, lead 0.536, margin 0.787, wins 4, I2) equals the report ✓ |
| Import | 67 files copied to `results/` (31 run JSONs, 31 `.pt`, frozen file and hash, 3 report files), none overwritten; log as `results/fd003_lr_kaggle_log.json`; local re-run of `fd003_lr.report` equals Kaggle's three report files ✓ |
"""
ROW = ("| 2026-10-25 | Record only, after the §24 run; no rule changed. Measured compute: kernel `ashdev07/rulkd-fd003lr-1` v1 "
       "(Tesla T4), \"done: 31 new runs in 13.3 min\" (0.22 GPU-hours against the §24.2 estimate of about 30 minutes); "
       "0 of 31 runs reached the 200-epoch cap | as the §19–§23 rows |")
N = """### N-093 — §24 run downloaded, checked, result (I2)
- **What we did:** on Yash's "continue" after the memory stop: re-downloaded in the foreground without the `.pt` files, then only the 31 planned `.pt` (verification §8.25); checks passed; imported 67 files and the log; local report equals Kaggle's; independent re-derivation agrees.
- **What we found:** F-026 — `D` bracketed at 2e-2 and `B` at 1e-2; with the cycle number `T` 9.530 vs `D` 10.066, lead 0.536 below the margin 0.787 (`D`'s sd), 4/5: not established (I2). H1 (F-025) does not survive.
- **Next:** Yash decides.
- **When:** 2026-10-25 IST. **Where:** `decision-log.md` F-026; `results/fd003_lr_report.txt`.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


p = "training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-25 | Harness for §24".encode("utf-8")
assert b.count(key) == 1
j = b.index(b"\r\n", b.index(key)) + 2
open(p, "wb").write(b[:j] + crlf(ROW + "\n") + b[j:])
for p, t in (("decision-log.md", F), ("verification-record.md", V), ("notes-for-selff.md", N)):
    b = open(p, "rb").read()
    assert b.endswith(b"\r\n")
    open(p, "wb").write(b + crlf(t))
for p in ("training-protocol.md", "decision-log.md", "verification-record.md", "notes-for-selff.md"):
    b = open(p, "rb").read()
    print(p, b.count(b"\r\n"), b.count(b"\n"))
