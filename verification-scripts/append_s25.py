S25 = """
## 25. Amendment I (v2.0, 2026-10-25) — does distillation help a student that has fewer engines than its teacher?

**Status: in force from 2026-10-25 (approved by Yash; §16 row of that date).** Decision log D-054.

Written after F-026, before any §25 code or run. Validation decides everything in 25.5; the test set is read once, at the end (25.6). Every rule of §2–§10 and §19–§24 applies unless stated here.

### 25.1 Why

On full data no teacher was established on FD001, FD002 or FD003 (F-021, F-022, F-024, F-026): the students match the teacher, so a distilled student has nothing to gain. The one place distillation helped was Amendment A2 (F-016): students trained on 25% / 50% of the engines with a full-data teacher. That result has three weaknesses: (1) it used the §7 settings (12-trial tuning, 60 epochs), not the §19–§20 settings; (2) the student alone was **not re-tuned at its fraction**, so part of the gain may be regularisation of a mistuned baseline, the pattern found in the published distillation papers (F-004); (3) it cannot say why distillation helped. The theory read in full (F-012 item 6) predicts that a good teacher helps when the student has fewer labelled examples than the teacher learned from, and not otherwise.

**Questions.** On validation, for students trained on a fraction f of the training engines:
- **Q1** Does distillation from the full-data teacher help, against the student alone **re-tuned at f**?
- **Q2 (data control)** Is the help due to the teacher having seen more engines? Distillation from a teacher `T` trained on the **same** f engines.
- **Q3 (size control)** Is the help due to the teacher being larger? Distillation from a teacher **of the student's own size** trained on the full data.
- **Q4** How much of the accuracy lost by having fewer engines does distillation recover?

### 25.2 Design

| Item | Value |
|---|---|
| Subsets | FD001, FD002, FD003 |
| Fractions f | 0.1, 0.25, 0.5 of the 80% training engines (`data.engine_fraction`, unchanged: seeded by the run seed, the same engines for every arm and for the fraction teacher): FD001/FD003 8, 20, 40 engines; FD002 21, 52, 104 |
| Students | `D`, `A`, `B`, `C` (985 to 18,625 weights) |
| Inputs | the 14 sensors, window 30, no cycle number (as §19–§20) |
| Validation engines | the full 20% of each seed, every fraction (unchanged) |
| Scaling | per-regime statistics of the full training split for every arm, as in §17 (so teacher and student see identical inputs). **Stated, not tested:** a student at f thus uses sensor means and sds from engines it does not train on; this is the same for every arm, including the student alone |
| Budget | 200 epochs, patience 20 (§19) |
| Selection seed | 0 (as §7 and §19); confirmation seeds **6–10** (as §20–§24) |

**Teachers (for seed s):**
- `T_full`: `T` at its step-2 setting on the full training split — the §20 runs (FD001, FD002) and §23 runs (FD003), seeds 0 and 6–10; **reused, not re-run**.
- `T_f`: `T` trained on the same f engines, at the setting chosen for `T` at f (25.3); new runs.
- `S_full`: the student's own architecture at its step-2 setting on the full training split — the §20 / §23 runs, seeds 0 and 6–10; **reused**.

**Arms at each (subset, f, student), seeds 6–10:** `alone` (at f); `kd_out` and `kd_attn` from each of `T_full`, `T_f`, `S_full` (losses §5.2–§5.3). Seven arms. Reference: the full-data student alone (`S_full`'s own runs).

### 25.3 Selection on seed 0 (validation), equal for every arm

1. **Students alone at f, and `T_f`:** the §19.3 search at f (step 1: lr {1e-3, 3e-4, 1e-4} × dropout {0.1, 0.3, 0.5} at wd 1e-2; step 2: wd {1e-1, 1}; step 3: noise {0.05, 0.1, 0.2}; §19 tie rules), then the result is compared with the model's full-data step-2 setting run at f; the lower validation RMSE wins (6 decimals; a tie keeps the full-data setting). At most 15 runs per model. The alone arm thus gets more tuning than any distillation arm (15 against 8), which is conservative for Q1.
2. **Distillation weights, per (subset, f, student, teacher):** the §7 procedure with the student's chosen setting at f: `kd_out` α ∈ {0.25, 0.5, 0.75, 1.0} → α*; `kd_attn` β ∈ {0.1, 0.3, 1, 3} with α*; ties towards the smaller α, β. 8 runs per teacher, the same for all three teachers (so Q2 and Q3 compare equally tuned arms).
3. All choices are frozen with SHA-256 before any seed 6–10 run of that subset.

### 25.4 Run count and compute

Per (subset, f): `T_f` ≤ 15 + 5; per student ≤ 15 + 3 × 8 + 7 × 5 = 74. Total ≤ 9 × (20 + 4 × 74) = **2,844 runs**, minus duplicates. Measured §17 times for fraction runs (60 epochs): 2–8 s alone, 3–22 s distilled. Estimate at 200 / 20: **10–13 GPU-hours**, in up to three kernels (one per subset) with time guard and resume by name. Week budget: about 21 GPU-hours left.

### 25.5 Decision rules (validation, seeds 6–10; fixed before any run)

For each (subset, f, student), with `m` = max(0.3, sd of `alone` at f):
- **Q1 / effect of an arm** (Δ = mean `alone` − mean arm): **helps** if Δ ≥ m and the arm is better on ≥ 4 of 5 paired seeds; **hurts** if −Δ ≥ m and worse on ≥ 4 of 5; otherwise **no detectable difference**. Primary arms: `kd_out` and `kd_attn` from `T_full` (72 cells).
- **Q2** for each distillation type: Δ_data = mean(from `T_f`) − mean(from `T_full`); **the teacher's extra engines matter** if Δ_data ≥ max(0.3, sd of the `T_full` arm) and `T_full` is better on ≥ 4 of 5; reversed → **the fraction teacher is better**; otherwise no detectable difference.
- **Q3**: the same with `S_full` in place of `T_f`: **teacher size matters** / **the same-size full-data teacher is better** / no detectable difference.
- **Q4**: gap G = mean `alone` at f − mean full-data student; recovered share R = Δ / G for each primary arm, reported where G ≥ m.
- **Reported for information:** teacher leads (`alone` at f − `T_full`, − `T_f`); every selection trial; chosen settings and α*, β*; best epochs and runs at the cap; Δ recomputed on validation windows ending at cycle ≥ 30 (no padding; F-018); a 95% bootstrap interval of Δ over the 5 seeds (descriptive only, 5 seeds).

**Summary statements (pre-set wording):** Q1 is answered per fraction by the number of cells (of 12 per fraction and type) rated helps / hurts; "distillation helps students with fewer engines" is written only for a fraction where helps ≥ 7 of 12 and hurts = 0 for that type.

### 25.6 Test read (once)

After the validation report is recorded in the decision log, every confirmation run of 25.2 and the full-data students are evaluated once on the test set (last window per test engine, `data.prepare_test` of the run's seed, as §9); the 25.5 rules are applied to test RMSE and reported as the final numbers. No choice is revisited after it.

### 25.7 Expected results (written before any run)

| Item | Expectation | Basis |
|---|---|---|
| Q1 at f = 0.25 | helps in most cells, `kd_attn` more than `kd_out` | F-016 A2 (25%): `kd_attn` helps 7/8, `kd_out` 5/8 — but alone not re-tuned there, so possibly smaller here |
| Q1 at f = 0.1 | helps at least as often as at 0.25 | larger gap to close; no measurement |
| Q1 at f = 0.5 | fewer helps | F-016 A2 (50%): smaller effects, FD002 teacher not ahead |
| Q2 | extra engines matter at 0.1 and 0.25 | F-012 item 6 (theory); no measurement |
| Q3 | no detectable difference in most cells | full-data results: size does not limit accuracy (F-014, F-021–F-026); no measurement of size as a teacher |

### 25.8 Code and checks needed before any run

- A driver `rulkd/fewer.py`: per subset, selection (25.3) → freeze (hash) → confirmation; asserts every reused `T_full` / `S_full` run exists; never loads a test file during training; time guard; resume by name; `--datasets` to split kernels. Report through new functions tested on synthetic data. Test read in a separate function, run once.
- Unit tests: fraction engines and counts; candidate lists and the full-data comparison; α/β trial lists; plan names (counts, disjoint from earlier names except the reused teachers and references); teacher names point at the reused runs; frozen round trip and tamper refusal; every 25.5 rule on synthetic data; no test file in the driver.
- CPU rehearsal at 1 epoch on a reduced plan, independent re-derivation from the raw JSONs, notebook check.

### 25.9 What this section cannot answer

Re-tuning beyond the §19 grid at each fraction (the §20 ladders are not repeated; the full-data setting is the only candidate outside the grid); self-distillation from the student at f; the cycle-number input; scaling statistics computed from the f engines alone; more than five seeds.
"""
ROW = ("| 2026-10-25 | **v2.0: Amendment I (§25) approved by Yash and in force, before any §25 code or run.** Students "
       "trained on 10 / 25 / 50% of the engines, re-tuned at each fraction, against distillation from a full-data "
       "teacher, a same-fraction teacher and a same-size full-data teacher; FD001–FD003; decision rules §25.5; one "
       "test read §25.6 | F-016 A2 was the only distillation gain; Yash: \"why dont we double down on this thing then, "
       "that student needs less data here\", \"we can go full\" (D-054) |")
D054 = """### D-054 — Amendment I (§25): distillation for students with fewer engines, with data and size controls; approved
- **What:** Yash (2026-10-25): "why dont we double down on this thing then, that student needs less data here"; deadline 72 hours, "we can go full - just make sure this has no assumptions, errors etc". Written as §25 (protocol v2.0) before any code or run.
- **Choices made in writing §25 (mine, recorded so they can be challenged):** the student alone re-tuned at every fraction with more trials than any distillation arm (the F-004 trap); α, β tuned equally for every teacher (so the controls are not handicapped); reused full-data teachers and students (no re-runs); seeds 0 / 6–10 and the §21.4-style rule (5 seeds, as §20–§24) rather than 10 seeds (compute and the 72-hour deadline); fractions 0.1 / 0.25 / 0.5; scaling statistics from the full split for every arm (as §17), stated as untested.
- **Alternatives not taken:** 10 confirmation seeds (about double the compute); two students only; self-distillation at f; tuning beyond the §19 grid at each fraction; recomputing scaling from the f engines (changes the teacher's inputs).
- **Status:** Approved.
"""
N094 = """### N-094 — §25 drafted after Yash's "double down" and "go full"
- **What we did:** read the proposal (`cs4 (2) (1).pdf`) in full: its deliverables (teacher, student, distillation with soft targets and feature alignment, evaluation of distillation in maintaining accuracy, trade-off analysis, LSTM baseline) are all covered by existing work; it does not promise that distillation beats the student alone. Read `amend.py`, `train.py`, `data.py`, `teacher_search.py`, `grid.py` for the fraction, teacher and loss code; measured §17 fraction run times (2–22 s at 60 epochs); checked that the §7 α, β belong to the old settings (so they are re-tuned). Wrote §25, §16 row, D-054 before any code or run.
- **Next:** `rulkd/fewer.py`, tests, rehearsal, independent check, notebooks, run, download, checks, validation report, one test read.
- **When:** 2026-10-25 IST. **Where:** `training-protocol.md` §25; `decision-log.md` D-054.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


p = "training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-25 | Record only, after the §24 run".encode("utf-8")
assert b.count(key) == 1
j = b.index(b"\r\n", b.index(key)) + 2
b = b[:j] + crlf(ROW + "\n") + b[j:]
assert b.endswith(b"\r\n")
open(p, "wb").write(b + crlf(S25))
for p, t in (("decision-log.md", D054), ("notes-for-selff.md", N094)):
    b = open(p, "rb").read()
    assert b.endswith(b"\r\n")
    open(p, "wb").write(b + crlf(t))
for p in ("training-protocol.md", "decision-log.md", "notes-for-selff.md"):
    b = open(p, "rb").read()
    print(p, b.count(b"\r\n"), b.count(b"\n"))
