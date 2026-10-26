import sys
root = sys.argv[1]
V = """### 8.20 §22 harness — checks before the §22 GPU run (2026-10-24, local CPU)

| Check | Result |
|---|---|
| Code changes | new `rulkd/teacher_age.py` (driver; asserts every §20 confirmation run and the 40 §21 age-arm runs exist; 10 `T` runs; report through `teacher_report.decide` unchanged, `T`'s gain for information); builder: `teacher_age` module, no `--seeds`. No change to `data.py`, `model.py`, `train.py`, `age_control.py`, `teacher_report.py` ✓ |
| Unit tests 53–56 | plan 10 names, all `T`, seeds 6–10, = §20 `T` setting + `age`, disjoint from every §20 and §21 name; the report reads exactly the §21 age-arm students and the new `T` runs (fake result files); §19.5 rule on synthetic age-arm data: `S*` chosen among age-given students, 0.3 floor, sd(`S*`) margin, 3 wins, ties toward `D`; `T` gain; no test-file access. `T` with age = 103,553 weights is test 46 ✓ |
| Full suite (CPU) | "99 passed, 4 skipped in 117.55s"; the 4 skipped are the GPU-only tests. The first full run failed test 54 only (`json` not imported in the test file); fixed in the test file, no code change ✓ |
| CPU rehearsal (`scratchpad/rehearse_tage.py`, copy of the 1-epoch §21 rehearsal folder; `results/` untouched) | "done: 10 new runs in 9.6 min"; new runs = the 10 planned `T` age runs; restart "done: 0 new runs"; report written ✓ |
| Independent re-derivation (`scratchpad/check_tage_independent.py`, no `rulkd` import) on the rehearsal | 10 planned, 0 missing, 0 unplanned; `T` params 103,553; `T` and `S*` means, lead, margin, wins, verdict, leads over every student and `T`'s gain equal the report ✓ |
| Notebook `code/kaggle/rulkd-tage-1` | 20 embedded files identical to local code (empty `__init__.py` written as `# empty module`); run cell `python -m rulkd.teacher_age --out results --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, kernel source `ashdev07/rulkd-age-1` (its log: "restored 790 result files", plus its 80 new runs and both frozen files) ✓ |

Rehearsal numbers come from 1-epoch runs and carry no information about §22's outcome.
"""
ROW = ("| 2026-10-24 | Harness for §22, before any §22 run; no rule changed. `rulkd/teacher_age.py` (driver + §22.4 "
       "report through the unchanged §19.5 code), builder entry, unit tests 53–56; no change to the training code | §22.6 |")
def crlf(s): return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
p = root + "/verification-record.md"
b = open(p, "rb").read()
if not b.endswith(b"\r\n"): b += b"\r\n"
open(p, "wb").write(b + crlf(V))
p = root + "/training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-24 | **v1.7: Amendment F".encode("utf-8")
assert b.count(key) == 1
i = b.index(key); j = b.index(b"\r\n", i) + 2
open(p, "wb").write(b[:j] + crlf(ROW + "\n") + b[j:])
for n in ("verification-record.md", "training-protocol.md"):
    b = open(root + "/" + n, "rb").read(); print(n, b.count(b"\r\n"), b.count(b"\n"))
