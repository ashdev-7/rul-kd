S24 = """
## 24. Amendment H (v1.9, 2026-10-25) — does H1 survive a wider learning-rate range for the students that ended at its top?

**Status: in force from 2026-10-25 (approved by Yash; §16 row of that date).** Decision log D-053.

Written after the §23 result (F-025), before any §24 code or run. Opens no test file. Every rule of §2–§10 and §19–§23 applies unless stated here.

### 24.1 Why

F-025 (H1): on FD003, with the cycle number given to every model, `T` 9.530 beats the best student `D` 10.256 by 0.726 (margin 0.515, 5/5). But `D` and `B` ended the §20 extension at learning rate 5e-3, **the top of the §20 learning-rate ladder**, so their learning-rate optimum was never bracketed (F-025, limit 2). A better-tuned `D` or `B` could narrow or remove the lead. The other students' ladder ends are dropout 0.0, which cannot go lower.

**Question:** when every student whose learning rate ended at the top of the §20 ladder gets that ladder continued, judged in the arm H1 is about (with the cycle number), is the teacher still established on FD003?

### 24.2 Procedure

1. **Students in scope:** every student (`D`, `A`, `B`, `C`) whose step-2 setting in `configs_frozen_fd003_extend.json` has learning rate 5e-3. Read from the frozen file at run time (hash checked); from F-025 this is `D` and `B`. The teacher is **not** extended: its learning rate (2e-3) did not end at a ladder end, and extra tuning of the teacher could only help it, so leaving it out makes this check conservative against H1.
2. **Ladder continuation:** learning rate 1e-2, 2e-2, 3e-2, 5e-2 (continuing the §20 ladder's 2e-3, 3e-3, 5e-3 pattern). Every other setting stays at its step-2 value.
3. **Selection (the §20.4 rule, in the age arm):** score = mean validation RMSE of seeds **0–2 with the cycle number**; the start score is the step-2 setting with the cycle number on seeds 0–2 (3 new runs per student); step up the continuation, accept a step if its score is strictly lower (6 decimals), stop at the first step not accepted or at the end. A run that diverges keeps validation RMSE infinite (`train.py`: no epoch improves on infinity) and so can never be accepted.
4. **Freeze** the chosen settings and every step with SHA-256 in `configs_frozen_fd003_lr.json`.
5. **Confirmation:** seeds **6–10 with the cycle number** at the chosen setting of every in-scope student that changed. A student that did not change keeps its §23 age runs.

At most 2 × (3 + 4 × 3) + 2 × 5 = **40 runs** (`D` 985, `B` 5,217 weights; median 32 s and 40 s per FD003 run in §23): about 30 minutes of GPU time.

### 24.3 Decision rule (fixed before any run)

- **Primary:** the §19.5 rule on the age arm, seeds 6–10, with each in-scope student at its §24 setting and `T`, and the students out of scope, at their §23 age runs; `S*` = the age-given student with the lowest mean. **I1** (teacher established: H1 survives) or **I2** (not).
- **Reported for information:** every ladder step and its score; whether a chosen learning rate is 5e-2 (the end of the continuation, so still not bracketed); for each in-scope student, seeds 6–10 with age at the old and new settings; `T`'s lead over every student; runs at the epoch cap.

**What follows:**
- **I1:** H1 stands against the ladder-end objection; the next step (a distillation section for FD003) is Yash's decision.
- **I2:** H1 does not survive the wider learning-rate range; the teacher is not established on FD003 once the students' learning rate is bracketed; reported as such.

### 24.4 Expected result (written before any run)

Uncertain. On seeds 0–2 without age, `D` and `B` improved at each learning-rate step up to 5e-3 (§23 ladder steps), which suggests (does not show) that a higher rate may help them further; whether it does so with the cycle number, and by enough to remove a 0.726 lead, has no measurement.

### 24.5 Code and checks needed before any run

- `rulkd/fd003_lr.py`: reads both §23 frozen files (hash checked, through `fd003.load_extend`), selects the students in scope, runs 24.2 with its own frozen file (hash checked, start and ladder asserted), time guard, resume by name; report through the unchanged `teacher_report.decide`. No change to any earlier module except the notebook builder's module list.
- Unit tests: scope from synthetic frozen settings (learning rate 5e-3 only; `T` never); the selection rule on synthetic scores (accept, stop, end of continuation, ties, an infinite score); plan names (at most 40, all FD003 age runs, disjoint from §23's except the reused §23 age runs); frozen round trip and tamper refusal; decision on synthetic data uses the new settings for in-scope students only; no test-file access.
- CPU rehearsal at 1 epoch on a copy of the 1-epoch §23 rehearsal folder; independent re-derivation from the raw JSONs; notebook with the §23 kernel attached as its source.

### 24.6 What this section cannot answer

Re-tuning every setting of every model with the cycle number (§23.8, F-025 limit 1); other settings of `D` and `B` after the learning-rate change (dropout, weight decay and noise stay at step 2); more seeds; test accuracy; distillation.
"""
ROW = ("| 2026-10-25 | **v1.9: Amendment H (§24) approved by Yash and in force, before any §24 code or run.** The learning-rate "
       "ladder continued (1e-2 … 5e-2) for every FD003 student whose step-2 learning rate is 5e-3, selected with the cycle "
       "number on seeds 0–2, confirmed on seeds 6–10; decision rule §24.3 | F-025: `D` and `B` ended at the top of the "
       "learning-rate ladder; my recommendation to settle this before any distillation; Yash: \"continue\" (D-053) |")
D053 = """### D-053 — Amendment H (§24): continue the learning-rate ladder for the FD003 students that ended at its top; approved
- **What:** after F-025 I recommended settling F-025's limit 2 (`D` and `B` at learning rate 5e-3, the top of the §20 ladder) before any distillation work, with going straight to a distillation section as the alternative. Yash (2026-10-25): "continue". Written as §24 (protocol v1.9) before any code or run.
- **Choices made in writing §24 (mine, recorded so they can be challenged):** selection in the age arm, because H1 is about that arm; the teacher left out, which makes the check conservative against H1; scope by a rule read from the frozen file (learning rate at the ladder top), not by naming models; continuation 1e-2, 2e-2, 3e-2, 5e-2; other settings fixed; the §20.4 acceptance rule unchanged.
- **Alternatives not taken:** re-tuning every setting of every model with the cycle number (larger, and it changes the teacher too; listed in §24.6); continuing the ladder in the arm without age and re-running both arms (does not judge the setting in the arm H1 is about); going straight to distillation (would rest on an unbracketed comparison).
- **Status:** Approved.
"""
N091 = """### N-091 — §24 drafted after Yash's "continue"
- **What we did:** read `train.py` for behaviour at high learning rates (gradient clipping 1.0, 3-epoch warm-up; a run whose validation is never finite keeps RMSE infinity and stops after the patience, so it can never be accepted); measured FD003 run times (`D` median 32 s, `B` 40 s); wrote §24, §16 row and D-053 before any code or run.
- **Next:** `rulkd/fd003_lr.py`, tests, rehearsal, independent check, notebook with the §23 kernel attached, push.
- **When:** 2026-10-25 IST. **Where:** `training-protocol.md` §24; `decision-log.md` D-053.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


p = "training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-25 | Record only, after the §23 run".encode("utf-8")
assert b.count(key) == 1
j = b.index(b"\r\n", b.index(key)) + 2
b = b[:j] + crlf(ROW + "\n") + b[j:]
assert b.endswith(b"\r\n")
open(p, "wb").write(b + crlf(S24))
for p, t in (("decision-log.md", D053), ("notes-for-selff.md", N091)):
    b = open(p, "rb").read()
    assert b.endswith(b"\r\n")
    open(p, "wb").write(b + crlf(t))
for p in ("training-protocol.md", "decision-log.md", "notes-for-selff.md"):
    b = open(p, "rb").read()
    print(p, b.count(b"\r\n"), b.count(b"\n"))
