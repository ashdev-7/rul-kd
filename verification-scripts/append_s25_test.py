F = """### F-028 — Amendment I (§25.6) test result, read once: distillation from the full-data teacher helps students with fewer engines on the test set too (`results/fewer_test_*`)
- **Read:** `python -m rulkd.fewer_test --out ../results --confirm-validation-recorded`, 2026-10-26, after F-027 was recorded; 1,380 runs scored (last window of every test engine, `data.prepare_test` of each run's seed), none missing. A first call with `python -P -m` stopped before importing anything (module not found; no test file opened, nothing written).
- **Q1 summary on test (12 cells per fraction; zero "hurts" for every `T_full` and `S_full` arm):**

| Fraction | `kd_out` from `T_full`: helps | `kd_attn` from `T_full`: helps | Statement |
|---|---|---|---|
| 0.10 | 5 / 12 | **7 / 12** | written for `kd_attn` |
| 0.25 | **11 / 12** | **11 / 12** | written for both |
| 0.50 | 6 / 12 | **8 / 12** | written for `kd_attn` (`kd_out` one cell short) |

- **Effect and gap recovered on test (primary arms):** mean Δ `kd_attn` 3.17 / 3.75 / 1.06, `kd_out` 2.30 / 3.28 / 0.68; median share recovered `kd_attn` 0.41 / 0.76 / 0.56, `kd_out` 0.18 / 0.78 / 0.36 at 0.10 / 0.25 / 0.50.
- **Mean test RMSE over the four students (alone → `kd_attn` from `T_full`; full-data alone):** FD001 24.39 → 22.11, 20.62 → 16.59, 18.22 → 16.83 (full data 16.13); FD002 20.62 → 15.85, 16.64 → 15.01, 15.51 → 14.75 (14.41); FD003 26.73 → 24.27, 21.89 → 16.30, 15.89 → 14.86 (14.36).
- **Q2 on test:** `T_full` better than `T_f` in 6 / 11 / 8 (`kd_attn`) and 4 / 10 / 5 (`kd_out`) of 12 cells; `T_f` better in 0. Distillation from `T_f` helps in 0–2 cells per fraction and hurts in 2 (FD002 `C`, 0.10, both losses).
- **Q3 on test:** no detectable difference between `T_full` and `S_full` in 8–12 of 12 cells; `T_full` better in at most 2, `S_full` better in at most 2.
- **Checks:** every test verdict recomputed from `fewer_test_runs.csv` without `rulkd`: 0 mismatches in 216 (verification §8.28).
- **Meaning:** the validation result (F-027) holds on the test set with the same pattern: the full-data teacher's knowledge of engines the student never saw is what helps; a same-fraction teacher does not help; teacher size does not matter. Limits as F-027 (§25.9).
"""
V = """### 8.28 §25.6 test read (2026-10-26, once)

| Check | Result |
|---|---|
| Order | F-027 (validation result) appended to the decision log before the read; `fewer_test_runs.csv` absent before, present after (the code refuses a second read) ✓ |
| Read | `python -m rulkd.fewer_test --out ../results --confirm-validation-recorded`, exit 0, 104 s; stdout saved as `results/fewer_test_stdout.txt`; 1,380 runs scored, 0 NaN. A first call with `-P` failed at module lookup before any import (no output files) ✓ |
| Independent recomputation | the 216 Q1 test verdicts and Δ recomputed from `fewer_test_runs.csv` without `rulkd`: 0 mismatches ✓ |
"""
N = """### N-097 — §25.6 test read done (F-028)
- **What we did:** the single test read after F-027 was recorded; independent recomputation of the test verdicts.
- **What we found:** F-028 — on test, `kd_attn` from the full-data teacher meets the pre-set statement at all three fractions, `kd_out` at 0.25; zero hurts for full-data teachers; the same-fraction teacher does not help; teacher size does not matter.
- **Next:** Yash decides on the write-up (report sections, figures) and on committing; deadline 2026-10-28.
- **When:** 2026-10-26 IST. **Where:** `decision-log.md` F-028; `results/fewer_test_report.txt`.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


for p, t in (("decision-log.md", F), ("verification-record.md", V), ("notes-for-selff.md", N)):
    b = open(p, "rb").read()
    assert b.endswith(b"\r\n")
    open(p, "wb").write(b + crlf(t))
for p in ("decision-log.md", "verification-record.md", "notes-for-selff.md"):
    b = open(p, "rb").read()
    print(p, b.count(b"\r\n"), b.count(b"\n"))
