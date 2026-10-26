F = """### F-025 — Amendment G (§23) result on FD003: without the cycle number the teacher is not established (G2); with it on both sides it is (H1) (validation only)
- **Run:** `ashdev07/rulkd-fd003-1` v1 (Tesla T4), "109 passed", "restored 0 result files", "done: 233 new runs in 139.9 min"; 2 of 233 runs reached the 200-epoch cap, both seed-0 search trials at learning rate 1e-4 (`B` dropout 0.5: 13.949, best epoch 198; `D` dropout 0.1: 11.509, best epoch 183), neither chosen; no confirmation or age run reached it. Checks: verification §8.23.
- **§23.4 decisions:**

| Rule | `T` (sd) | `S*` (sd) | Lead of `T` | Margin | `T` wins | Outcome |
|---|---|---|---|---|---|---|
| §19.5 on seeds 1–5, step-1 settings (information) | 12.806 (0.951) | `D` 12.581 (0.823) | −0.224 | 0.823 | 2/5 | not established |
| **Primary:** §19.5 on seeds 6–10, step-2 settings | 11.482 (0.594) | `A` 11.342 (0.528) | −0.139 | 0.528 | 2/5 | **G2, not established** |
| **With age on both sides:** §19.5 on the age arm | 9.530 (0.390) | `D` 10.256 (0.515) | **+0.726** | 0.515 | **5/5** | **H1, established** |

- **`T`'s lead over every student:** without age (step 2) `D` −0.050 (2/5), `A` −0.139 (2/5), `B` +0.674 (4/5), `C` +1.129 (5/5); with age `D` +0.726 (5/5), `A` +0.819 (5/5), `B` +1.471 (5/5), `C` +2.347 (5/5).
- **Gain from the cycle number (§21.4 quantities, seeds 6–10):** `T` 11.482 → 9.530, Δ +1.951, margin 0.594, 5/5 (materially helps); `D` Δ +1.175 (5/5, materially); `A` Δ +0.993 (4/5, materially; `S*`, so outcome E1); `B` Δ +1.155 (5/5, materially); `C` Δ +0.733 (4/5, below its margin 0.858). On FD003 the age input helped `T` more than any student; on FD001/FD002 it did not (F-024). Why is not tested.
- **Settings (step 1 → step 2):** `T` lr 1e-3→2e-3, dropout 0.1→0.0, wd 1, noise 0.2; `D` lr 1e-3→5e-3, dropout 0.1, wd 0.1, noise 0.2; `A` lr 1e-3→2e-3, dropout 0.1→0.0, wd 1, no noise; `B` lr 1e-3→5e-3, dropout 0.5, wd 0.1, noise 0.1; `C` dropout 0.1→0.0, lr 1e-3, wd 1, noise 0.1. 21 ladder steps. **Ended at a ladder end:** `T`, `A`, `C` at dropout 0.0 (the floor); **`D` and `B` at learning rate 5e-3, the top of the §20 ladder**, so their learning-rate optimum is not bracketed.
- **Sanity check:** every step-2 and age run is below half of the constant predictor on every seed (worst 13.602 against 41.2–42.6).
- **Meaning, within what was tested:** on FD003 validation, with the cycle number given to every model, a teacher better than its best student by the §19.5 margin exists, the first in this study; by §23.4, distillation on FD003 becomes possible and any distillation run is a new section approved by Yash. Without the cycle number the FD001/FD002 result holds on FD003.
- **Limits of this result (recorded, not tested):** (1) the age arm uses the settings tuned without age, for the teacher and the students alike (§23.8); (2) the best age-given student `D` ended at the top of the learning-rate ladder, so a further-tuned `D` might narrow the 0.726 lead; (3) one set of five seeds; (4) validation only, the test set stays closed; (5) the same 14 sensors (`s10` not added).
"""
V = """### 8.23 Kaggle run `ashdev07/rulkd-fd003-1` v1 (Amendment G, 233 GPU runs) — download and checks (2026-10-25, validation only)

| Check | Result |
|---|---|
| Kernel log | "restored 0 result files from earlier versions"; Tesla T4; "109 passed in 74.85s"; both frozen files written; "done: 233 new runs in 139.9 min"; no traceback; report printed ✓ |
| Download | full output, `downloads/rulkd-fd003-1-v1`, 519 files, CLI exit 0 (moved to the background by the 10-minute tool limit; finished on its own) ✓ |
| Sources (`scratchpad/verify_fd003_download.py`) | 21 files: identical, except `grid.py` and `report.py` (line endings only) and `rulkd/__init__.py` (the notebook writes `# empty module`) ✓ |
| Frozen files | both load through `fd003.load_search`/`load_extend` (SHA-256, models, subsets, seeds, ladders, start = search settings asserted); budget 200 / 20 in both ✓ |
| The runs | planned 233 = on disk 233; none already in `results/` (no local FD003 run existed); names re-derived from cfg; all cuda, budget 200 / 20, subset FD003, `.pt` present; params `T` 103,489 / 103,553 with age, `D` 985 / 993, `A` 18,625 / 18,657, `B` 5,217 / 5,233, `C` 2,993 / 3,009; 2 at the cap (seed-0 search trials at lr 1e-4, not chosen) ✓ |
| Independent re-derivation (`scratchpad/check_fd003_independent.py`, no `rulkd` import, budget 200 20) | search choice = frozen step 1; extension = frozen step 2 and all 21 ladder steps equal; 233 planned, 0 missing, 0 unplanned, no problems; the three §19.5 rows equal the report (G2, H1); §21.4 quantities and `T`'s gain as reported; constant-predictor check passes on seeds 6–10 ✓ |
| Import | 474 files copied to `results/` (466 run files, 4 frozen-file files, 4 report files), no name clash; log as `results/fd003_kaggle_log.json`; local re-run of `fd003.report` on `results/` equals Kaggle's four report files (modulo CRLF) ✓ |
"""
ROW = ("| 2026-10-25 | Record only, after the §23 run; no rule changed. Measured compute: kernel `ashdev07/rulkd-fd003-1` v1 "
       "(Tesla T4), \"done: 233 new runs in 139.9 min\" (2.33 GPU-hours against the §23.6 estimate of about 3); 2 of 233 runs "
       "reached the 200-epoch cap (seed-0 search trials, not chosen) | as the §19–§22 rows |")
N = """### N-090 — §23 run downloaded, checked, result (G2 without age, H1 with age)
- **What we did:** on Yash's "continue": kernel COMPLETE; full output downloaded (519 files) into `downloads/rulkd-fd003-1-v1`; checks of verification §8.23 passed; imported 474 files and the log (`results/fd003_kaggle_log.json`); local report equals Kaggle's; independent re-derivation agrees.
- **What we found:** F-025 — without age `T` 11.482 vs `A` 11.342 (2/5): not established (G2); with age on both sides `T` 9.530 vs `D` 10.256, lead 0.726 ≥ margin 0.515, 5/5: established (H1), the first established teacher in the study. `D` and `B` ended at the top of the learning-rate ladder.
- **Next:** Yash decides; any distillation run on FD003 is a new section approved by Yash (§23.4).
- **When:** 2026-10-25 IST. **Where:** `decision-log.md` F-025; `results/fd003_report.txt`.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


p = "training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-25 | Harness for §23".encode("utf-8")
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
