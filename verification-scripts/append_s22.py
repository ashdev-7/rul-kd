import sys
root = sys.argv[1]
S22 = """
## 22. Amendment F (v1.7, 2026-10-24) — given the cycle number too, is the teacher better than its students?

**Status: in force from 2026-10-24 (approved by Yash; §16 row of that date).** Decision log D-051.

Written after the §21 result (F-023), before any §22 code or run. This section opens **no test file**. Every rule of §2–§10, §19.2, §20.2 and §21.2 applies unless stated here.

### 22.1 Why

§21 gave the cycle number to the students only. With it, the best student is better than the §20 teacher, which did not have it (FD001 `A` 12.440 vs `T` 13.405; FD002 every student) — not a like-for-like comparison (§21.7: "whether age helps `T`" not answered). The premise of the study (D-045) is a teacher better than its students; this section asks it again with both sides given the same input.

**Question:** on validation, when the teacher is also given the cycle number, is it better than the best age-given student by the §19.5 margin?

### 22.2 Fixed and changed

- **Fixed:** everything of §21.2, and `T` at its §20 setting (`configs_frozen_extend.json`, hash checked), not re-tuned; seeds 6–10; 200 epochs, patience 20.
- **Changed:** `T` gets the cycle-number channel exactly as the students in §21.2 (same scaling, padding, no noise on it); `T` gains 64 weights (103,553).
- **Students:** the 40 §21 age-arm runs (no new run).

### 22.3 Runs

`T` × 2 subsets × 5 seeds = **10 new runs**. From the §20 `T` runs of the same settings (T4, 10 runs, 560 s of training in all), about 10 GPU-minutes plus the notebook's setup and tests; time guard 11 h; resume by run name.

### 22.4 Decision rule (fixed before any run)

The **§19.5 rule** applied to the age arm, per subset, on seeds 6–10: `S*` is the age-given student with the lowest mean (ties toward the order `D`, `A`, `B`, `C`); the teacher is **established with age** if mean(`T` with age) ≤ mean(`S*`) − max(0.3, sd(`S*`)) and `T` with age beats `S*` in at least 4 of the 5 paired seeds. The rule is computed by the §19.5 code (`teacher_report.decide`) unchanged.

Outcomes per subset:
- **F1 — established with age:** with the same inputs the teacher is better than its students; the distillation design (§19.5, first outcome) becomes possible with age-given models. Any re-run is a new section approved by Yash.
- **F2 — not established with age:** giving both sides the cycle number does not produce a teacher better than its students; Route A's answer (F-021, F-022) stands with the age input too. The next step is Yash's decision.

Also reported, for information only: `T`'s gain from the cycle number (the §21.4 Δ, wins and "materially helps" for `T`), `T`'s lead over every age-given student, best epochs, epochs run, runs at the epoch cap.

### 22.5 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| Teacher established with age, FD001 | uncertain | needs mean(`T` with age) ≤ 12.440 − 0.539 = 11.901, a gain of at least 1.504 over `T` without age (13.405); the largest student gain in §21 was 1.046 (`A`); no measurement of `T` with age |
| Teacher established with age, FD002 | uncertain | `S*` with age is `D` (15.001, sd 0.574); needs mean(`T` with age) ≤ 14.427, a gain of at least 1.916 over 16.343; the largest student gain in §21 was 1.345 (`A`) |

### 22.6 Code and checks needed before any run

- A driver that reads the §20 frozen settings, asserts the 40 §21 age-arm runs exist, runs the 10 `T` runs, never loads a test file, resumes by name, has a time guard, and a report that applies 22.4 through `teacher_report.decide`.
- No change to `data.py`, `model.py`, `train.py` (they already allow `age` for `T`); unit tests: plan = 10 names, disjoint from every §20 and §21 name; the age-arm students in the report are exactly the §21 names; `T`'s parameter count with age; decision rule on synthetic numbers including `S*` chosen among age-given students; no test file opened.
- CPU rehearsal at 1 epoch and an independent re-derivation of 22.4 from the raw JSONs.

### 22.7 What this section cannot answer

Whether re-tuning `T` (or the students) with the age input changes the result; whether another encoding of age or the full history helps more; anything about distillation, Chronos-2 or test accuracy.
"""
ROW = ("| 2026-10-24 | **v1.7: Amendment F (§22) approved by Yash and in force, before any §22 code or run.** "
       "The teacher at its §20 setting, seeds 6–10, with the cycle number as an extra input, judged against the "
       "§21 age-given students by the §19.5 rule | §21 compared age-given students with a teacher without age "
       "(§21.7); Yash: \"okay continue\" in reply to my proposal to give the teacher the age input too (D-051) |")
D051 = """### D-051 — Amendment F (§22): give the teacher the cycle number too; approved
- **What:** after reporting F-023 I proposed: "The cheapest informative follow-up is to rerun the teacher with the age input too, about 10 runs and well under an hour ... Want me to draft that as the next amendment?" Yash (2026-10-24): "okay continue". Written as §22 (protocol v1.7) before any code or run; carried through without further stops (memory: autonomy on approved work), all checks kept.
- **Choices made in writing §22 (mine, recorded so they can be challenged):** `T` at its §20 setting without re-tuning (as the students in §21); seeds 6–10 so the students' age runs already exist; `S*` chosen among the age-given students (like for like), which on the §21 numbers is `A` on FD001 and `D` on FD002 (15.001 vs `B` 15.004); rule computed by the unchanged §19.5 code.
- **Alternatives not taken:** re-tuning `T` with age (hundreds of runs, and the students were not re-tuned either); comparing with the §21 `S*` chosen without age (not like for like).
- **Status:** Approved.
"""
N085 = """### N-085 — §22 drafted after Yash's "okay continue"
- **What we did:** wrote §22 (Amendment F, v1.7), §16 row and D-051 before any code or run.
- **Why:** §21's teacher comparison was not like for like (the teacher had no age input); the study's premise is a teacher better than its students.
- **Next:** driver `rulkd/teacher_age.py`, tests, rehearsal, push, run, download, check, report.
- **When:** 2026-10-24 21:25 IST. **Where:** `training-protocol.md` §22; `decision-log.md` D-051.
"""
def crlf(s): return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
p = root + "/training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-24 | Record only, after the §21 run".encode("utf-8")
i = b.index(key); j = b.index(b"\r\n", i) + 2
assert b.count(key) == 1
b = b[:j] + crlf(ROW + "\n") + b[j:]
if not b.endswith(b"\r\n"): b += b"\r\n"
b += crlf(S22)
open(p, "wb").write(b)
for name, text in (("decision-log.md", D051), ("notes-for-selff.md", N085)):
    p = root + "/" + name
    b = open(p, "rb").read()
    if not b.endswith(b"\r\n"): b += b"\r\n"
    open(p, "wb").write(b + crlf(text))
for name in ("training-protocol.md", "decision-log.md", "notes-for-selff.md"):
    b = open(root + "/" + name, "rb").read()
    print(name, b.count(b"\r\n"), b.count(b"\n"))
