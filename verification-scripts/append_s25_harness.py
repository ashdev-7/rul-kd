V = """### 8.26 §25 harness — checks before the §25 GPU runs (2026-10-25, local CPU)

| Check | Result |
|---|---|
| Code changes | new `rulkd/fewer.py` (selection §25.3 → frozen file per subset with SHA-256 → seeds 6–10; reused-run assertion; §25.5 rules; padding re-score) and `rulkd/fewer_test.py` (the single §25.6 test read: refuses to run without `--confirm-validation-recorded` and if `fewer_test_runs.csv` exists); builder: `fewer` module, `--datasets` in the run arguments. No change to any earlier module |
| Reused runs (local `results/`) | `T` and the four students at their step-2 settings, seeds 0 and 6–10, FD001–FD003: 90 of 90 present ✓ |
| Unit tests 69–77 | constants; fraction engine counts 8/20/40 and 21/52/104, validation windows identical at every fraction; end cycles align with the labels window by window; search trials (14 + full-data setting = 15 names), α/β trials; teacher names equal the reused §20/§23 run names (T_full, S_full) and the T_f run of the same seed; plan 435 confirmation runs and 948 names per subset (§25.4), disjoint from the reused runs and from §23, every teacher planned or reused and of the same seed, T_f before its students; frozen round trip, tamper, wrong full-data settings, a setting not chosen by the search, wrong seeds all refused; every §25.5 rule on synthetic data (helps / hurts / no difference, 0.3 floor and sd margin, 3 of 5 seeds, Q2 / Q3 both directions, recovered share, summary statement needs 12 cells, ≥ 7 helps and 0 hurts, only `T_full` arms); no test file in `fewer.py`; the test read refuses a second read and needs its flag ✓ |
| Full suite (CPU) | "120 passed, 4 skipped in 70.88s"; the 4 skipped are the GPU-only tests ✓ |
| CPU rehearsal (`scratchpad/rehearse_fewer.py`; 1 epoch; reduced plan: fractions 0.1 / 0.25, students `D` / `B`, all three teachers and seven arms; FD001 and FD003, one call per subset, then a combined report; base = the 1-epoch §20 and §23 rehearsals; `results/` untouched) | FD001 "done: 336 new runs in 6.5 min", frozen; FD003 (resumed by name after a 9.5-minute chunk ended) frozen, 237 more runs; new runs 672 = planned 672; restart "done: 0 new runs"; per-subset and combined reports written; the padding re-score reproduced every stored validation RMSE within 1e-3 (asserted) ✓ |
| Independent re-derivation (`scratchpad/check_fewer_independent.py`, no `rulkd` import) on the rehearsal | every search step, full-data comparison and α/β choice equals the frozen files; all 672 new runs used by the re-derivation, 0 unused; 48 effect rows and 32 control rows equal the report (0 mismatches). First pass stopped on a fault in the checker (its run key lacked `age`, so the §23 age runs in the base collided); corrected ✓ |
| Restore simulation | the `results/` of the attached outputs (`rulkd-tage-1`, `rulkd-fd003-1`, both downloaded and verified in §8.21 / §8.23) contain the three frozen files with hashes and all 180 reused files (`.json` + `.pt`); `full_settings` from them equals the local one ✓ |
| Notebooks `code/kaggle/rulkd-fewer-fd001`, `-fd002`, `-fd003` | 24 embedded files identical to local code in each; run cell `python -m rulkd.fewer --out results --datasets FD00x --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, kernel sources `rulkd-tage-1` and `rulkd-fd003-1` ✓ |

Rehearsal numbers come from 1-epoch runs and carry no information about §25's outcome.
"""
ROW = ("| 2026-10-25 | Harness for §25, before any §25 run; no rule changed. `rulkd/fewer.py`, `rulkd/fewer_test.py`, "
       "builder entry, unit tests 69–77; no change to any earlier module | §25.8 |")
N = """### N-095 — §25 built, checked and pushed (three kernels, one per subset)
- **What we did:** `rulkd/fewer.py`, `rulkd/fewer_test.py`, tests 69–77; rehearsal at 1 epoch on a reduced plan (FD001 + FD003, two fractions, two students, all teachers and arms); independent re-derivation; full suite; simulated the kernel restore from the verified downloads; built and checked three notebooks; pushed.
- **What we found:** all checks passed (verification §8.26); one fault in my own checker (run key without `age`), corrected; no fault in the driver.
- **Next:** wait for the three runs, download (foreground, no `.pt` first), checks, combined validation report, decision-log entry, then the single test read.
- **When:** 2026-10-25 IST. **Where:** `verification-record.md` §8.26; `code/kaggle/rulkd-fewer-fd00x`.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


p = "training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-25 | **v2.0: Amendment I (§25)".encode("utf-8")
assert b.count(key) == 1
j = b.index(b"\r\n", b.index(key)) + 2
open(p, "wb").write(b[:j] + crlf(ROW + "\n") + b[j:])
for p, t in (("verification-record.md", V), ("notes-for-selff.md", N)):
    b = open(p, "rb").read()
    assert b.endswith(b"\r\n")
    open(p, "wb").write(b + crlf(t))
for p in ("training-protocol.md", "verification-record.md", "notes-for-selff.md"):
    b = open(p, "rb").read()
    print(p, b.count(b"\r\n"), b.count(b"\n"))
