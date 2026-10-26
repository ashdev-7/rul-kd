import sys
S23 = """
## 23. Amendment G (v1.8, 2026-10-25) — does the result hold on FD003? (the §19–§22 chain on a third subset)

**Status: in force from 2026-10-25 (approved by Yash; §16 row of that date).** Decision log D-052.

Written after the §22 result (F-024), before any FD003 code or run. This section opens **no test file of any subset** (the loader's row, engine and shortest-length assertions on `test_FD003.txt` run inside the unit tests only, as for FD001 and FD002; `RUL_FD003.txt` is read only for its length). Every rule of §2–§10 and §19–§22 applies unless stated here.

### 23.1 Why

On FD001 and FD002 the teacher was never established: not after the §19 search (F-021), not after the §20 extension (F-022), not with the cycle number on both sides (F-024). Yash asked whether this is a property of these subsets. FD003 differs from FD001 in one respect stated by the data's readme: **two fault modes** (HPC and fan degradation) instead of one, with the same single operating condition and the same number of training engines. If a larger model has an advantage anywhere in C-MAPSS's single-condition data, a second fault mode is a plausible place for it; whether it does is untested.

**Question:** on FD003 validation, run through the same procedure as FD001 and FD002, is the teacher better than its best student by the §19.5 margin — without the cycle number, and with it on both sides?

### 23.2 Data (checked on the local copy before this section was written)

| Item | FD003 | Check |
|---|---|---|
| `train_FD003.txt` | 24,720 rows, 100 engines, lengths 145–525 cycles (median 220.5) | loader asserts rows and engines |
| `test_FD003.txt` | 16,596 rows, 100 engines, shortest 38 cycles (≥ 20, so §2.6 is unchanged) | loader asserts, unit tests only |
| Operating regimes | 1 key, `(0, 0, 100)`, as FD001 | loader asserts 1 |
| Split per seed (§3) | 80 / 20 engines; seed 0: 18,471 training / 4,349 validation windows | — |
| Kaggle copy (`behrad3d/nasa-cmaps`) | file sizes equal the local copy (4,213,862 / 2,826,651 / 428 bytes) | — |

**Inputs: the same 14 sensors as §2.2.** Measured on FD003 training rows: `s1`, `s5`, `s16`, `s18`, `s19` are constant (sd ≤ 4e-15); `s6` takes 17 values (sd 0.018; correlation with the capped label −0.10); **`s10` takes 4 values (1.29–1.32; sd 0.0035) and correlates −0.50 with the capped label**, while it is constant on FD001. `s10` is **not** added: the question is whether the FD001/FD002 result holds with the same models and inputs, and both the teacher and every student get the same inputs, so the comparison stays like for like. Whether `s10` changes the answer is listed in 23.8.

### 23.3 Procedure — the §19, §20, §21 and §22 rules, applied to FD003 alone

1. **Search (§19.3, unchanged):** seed 0, 14 trials per model (`T`, `D`, `A`, `B`, `C`; same grids, tie rules, 200 epochs, patience 20); chosen settings frozen with SHA-256 in `configs_frozen_fd003_search.json`; then seeds **1–5** of each chosen setting (§19.4). 95 runs.
2. **Extension (§20.3–§20.4, unchanged):** from the frozen step-1 settings, each setting at an edge of the §19 range is extended along the §20 ladders in the §20 order, judged on the mean of seeds **0–2**; settings and every ladder step frozen in `configs_frozen_fd003_extend.json`; then seeds **6–10** of every chosen setting, and of the step-1 setting of every model that changed (§20.5). At most 3 runs per ladder step; on FD001 this stage took 108 new runs.
3. **Age arm (§21.2, §22.2, unchanged):** every model (`T` and the four students) at its step-2 setting, seeds **6–10**, with the cycle number as an extra input. 25 runs.

### 23.4 Decision rules (fixed before any run)

- **Primary — without age (the §20.5 use of §19.5):** on seeds 6–10 of the step-2 settings, `S*` = the student with the lowest mean; the teacher is **established on FD003** if mean(`T`) ≤ mean(`S*`) − max(0.3, sd(`S*`)) and `T` beats `S*` in at least 4 of 5 paired seeds. Outcome **G1** (established) or **G2** (not).
- **With age on both sides (§22.4):** the same rule on the age arm, `S*` chosen among the age-given students. Outcome **H1** or **H2**.
- **Reported in full, for information:** the §19.5 rule on seeds 1–5 of the step-1 settings (as F-021); every trial and ladder step, and which settings ended at a ladder end; the §21.4 quantities for every student and for `T` (E1/E2 read on `S*` without age); `T`'s lead over every student in both arms; best epochs, epochs run, runs at the cap; and a sanity check: the constant predictor (training-label mean of each seed) on validation, and whether every step-2 run is below half of it (§16, v1.1 row).

**What follows:**
- **G1 or H1:** on FD003 a teacher better than its students exists; distillation on FD003 becomes possible. Any distillation run is a new section approved by Yash.
- **G2 and H2:** the FD001/FD002 result holds on FD003 within what was tested; reported as such. The next step is Yash's decision.

### 23.5 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| G (teacher established without age) | uncertain | FD001, same engine count and one condition: not established (lead +0.08, margin 0.62); FD003's second fault mode makes the mapping from sensors to RUL less uniform, which might favour a larger model — no measurement |
| H (with age) | uncertain | FD001/FD002: the cycle number helped `T` (0.48 / 1.07) no more than the best students (F-024); no measurement on FD003 |

### 23.6 Compute

From the FD001 runs of the same stages (§19: 95 runs, 60.1 min; §20: 108 new runs, 66.2 min; §21–§22 FD001 share: about 10 min) and FD003's 1.25× more training windows: about **3 GPU-hours** in one session; time guard 11 h; resume by run name in a second session if the guard stops it.

### 23.7 Code and checks needed before any run

- `data.EXPECTED` gains FD003 (24,720 / 100; 16,596 / 100; 1 regime); nothing else in `data.py`, `model.py`, `train.py` changes.
- The FD001/FD002 drivers' plan functions take the subset list as an optional argument whose default is the current one; with the default, every name and every report is unchanged (checked against the stored results).
- A driver `rulkd/fd003.py` running 23.3 in order with its own frozen files (hash checked, plan asserted), time guard, resume by name, never loading a test file; a report applying 23.4 through the unchanged `teacher_report.decide`, `age_control.decide` and `teacher_age.teacher_gain`.
- Unit tests: FD003 loads with the asserted counts and windows; default-argument plans unchanged; FD003 plan sizes and names (95 search names; extension bounded as §20.4; 25 age names; all FD003, disjoint from FD001/FD002); frozen round trip and tamper refusal; no test-file access.
- CPU rehearsal of the whole chain at 1 epoch, and an independent re-derivation of every 23.4 number from the raw JSONs.

### 23.8 What this section cannot answer

FD004 (six conditions and two fault modes); whether adding `s10` (or other FD003-specific inputs) changes the answer; whether re-tuning with the age input changes it; anything about distillation or test accuracy.
"""
ROW = ("| 2026-10-25 | **v1.8: Amendment G (§23) approved by Yash and in force, before any §23 code or run.** The §19–§22 "
       "chain (search, extension, age arm) on FD003, same models and 14 sensors, decision rules §23.4 | Whether the "
       "FD001/FD002 result is a property of those subsets; Yash: \"yes, lets go for fd003 - make sure this has no loose "
       "ends at all\" (D-052) |")
D052 = """### D-052 — Amendment G (§23): the §19–§22 chain on FD003; approved
- **What:** after F-024 I offered three options (accept the result; Route B; a harder subset such as FD003/FD004) and leaned to the first, possibly with the third as a check of generality. Yash (2026-10-25): "yes, lets go for fd003 - make sure this has no loose ends at all". Written as §23 (protocol v1.8) before any code or run; carried through without further stops (memory: autonomy on approved work), all checks kept.
- **Choices made in writing §23 (mine, recorded so they can be challenged):** the whole chain, not one stage — search (§19), extension (§20), age arm for every model (§21/§22) — so FD003 gets every test FD001/FD002 got; same seeds (0, 1–5, 0–2, 6–10) and rules; same 14 sensors although `s10` varies on FD003 (correlation −0.50 with the label): adding it would change the inputs, not test generality, and both sides get the same inputs; the age arm at the step-2 settings, not re-tuned (as §21/§22).
- **Alternatives not taken:** FD004 now (Yash named FD003); adding `s10` (listed in §23.8 as a follow-up); a separate test-set evaluation (the test set stays closed).
- **Status:** Approved.
"""
N088 = """### N-088 — §23 (FD003) drafted after Yash's "go for fd003"
- **What we did:** measured FD003 on the local copy (counts, regimes, lengths, constant sensors, `s10`/`s6` variation, windows per split; test file: counts and shortest length only) and the Kaggle copy's file sizes; wrote §23, §16 row and D-052 before any code or run.
- **What we found:** FD003 = 24,720 rows / 100 engines / 1 regime / shortest test engine 38; `s10` varies on FD003 (4 values, correlation −0.50 with the capped label) and is constant on FD001.
- **Next:** generalise the plan functions (defaults unchanged), `data.EXPECTED`, `rulkd/fd003.py`, tests, rehearsal, push, run, download, check, report.
- **When:** 2026-10-25 IST. **Where:** `training-protocol.md` §23; `decision-log.md` D-052.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


p = "training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-24 | Record only, after the §22 run".encode("utf-8")
assert b.count(key) == 1
j = b.index(b"\r\n", b.index(key)) + 2
b = b[:j] + crlf(ROW + "\n") + b[j:]
assert b.endswith(b"\r\n")
open(p, "wb").write(b + crlf(S23))
for p, t in (("decision-log.md", D052), ("notes-for-selff.md", N088)):
    b = open(p, "rb").read()
    assert b.endswith(b"\r\n")
    open(p, "wb").write(b + crlf(t))
for p in ("training-protocol.md", "decision-log.md", "notes-for-selff.md"):
    b = open(p, "rb").read()
    print(p, b.count(b"\r\n"), b.count(b"\n"))
