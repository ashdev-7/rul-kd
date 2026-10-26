V = """### 8.24 §24 harness — checks before the §24 GPU run (2026-10-25, local CPU)

| Check | Result |
|---|---|
| Code changes | new `rulkd/fd003_lr.py` (scope read from the §23 frozen file, the §24.2 ladder rule, own frozen file with SHA-256, report through the unchanged `teacher_report.decide`); builder: `fd003_lr` module, no `--seeds`. Every other shipped module identical to the code that ran §23 (`downloads/rulkd-fd003-1-v1/rulkd`, line endings aside) ✓ |
| Unit tests 63–68 | scope (lr 5e-3 only, never `T`, none when no student is at the top); the ladder rule on synthetic scores (accept while falling, stop at the first rise, to the end of the continuation, a 6-decimal tie refused, an infinite score refused); plan at most 40 names, all FD003 age runs of in-scope students, disjoint from every §23 name, replay must lead to the frozen setting; frozen round trip, tamper, wrong start and wrong ladder refused; report from fake result files uses the new setting only for the changed student, outcome I2 at a 0.25 lead and I1 with `S*` = `A` when the changed student got worse; no test-file access ✓ |
| Faults found by the tests before any run | (1) in the code: `load_lr` compared the order of the frozen file's keys with the scope order, but `_freeze` sorts keys (`B` before `D`), so the real run would have stopped right after freezing; now compared as sets, and the report lists students in model order; (2) in the tests: a stand-in §23 file whose start did not lead to its settings, and a 0.3 lead against the 0.3 floor (established, as in §8.20); both test fixtures corrected ✓ |
| Full suite (CPU) | "111 passed, 4 skipped in 193.79s"; the 4 skipped are the GPU-only tests ✓ |
| CPU rehearsal (`scratchpad/rehearse_fd003_lr.py`, 1 epoch, on a copy of the 1-epoch §23 rehearsal; `results/` untouched) | scope there `D`, `A`, `C` (a different set from the real one); `C` moved to 1e-2, the rest refused at the first step; "done: 26 new runs in 4.1 min"; new runs 26 = planned 26, none overlapping §23; restart "done: 0 new runs"; report written ✓ |
| Independent re-derivation (`scratchpad/check_fd003_lr_independent.py`, no `rulkd` import) on the rehearsal | scope, start, every ladder step, chosen settings equal the frozen file; 26 new, 0 missing, 0 unplanned; decision values and outcome equal the report ✓ |
| Dry check on the real §23 results | scope `D`, `B` (as §24.2 states); 25 §23 age runs present; no §24 frozen file yet; local §23 frozen files byte-identical to the §23 download ✓ |
| Notebook `code/kaggle/rulkd-fd003lr-1` | 22 embedded files identical to local code (empty `__init__.py` written as `# empty module`); run cell `python -m rulkd.fd003_lr --out results --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, kernel source `ashdev07/rulkd-fd003-1` ✓ |

Rehearsal numbers come from 1-epoch runs and carry no information about §24's outcome.
"""
ROW = ("| 2026-10-25 | Harness for §24, before any §24 run; no rule changed. `rulkd/fd003_lr.py`, builder entry, unit tests "
       "63–68; no change to any earlier module | §24.5 |")
N = """### N-092 — §24 built, checked and pushed
- **What we did:** wrote `rulkd/fd003_lr.py` and tests 63–68; rehearsal at 1 epoch on a copy of the §23 rehearsal (one foreground run, no memory stop); independent re-derivation; full suite; dry check of the scope on the real §23 results (`D`, `B`); built and checked the notebook `rulkd-fd003lr-1` (attached: `rulkd-fd003-1`); pushed.
- **What we found:** the tests caught one code fault before any run (key order of the frozen file; the run would have stopped after freezing) and two faults in my own test fixtures; all corrected. Details: verification §8.24.
- **Next:** wait for the run (about 30 minutes), download, check, import, report I1/I2.
- **When:** 2026-10-25 IST. **Where:** `verification-record.md` §8.24; `code/kaggle/rulkd-fd003lr-1`.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


p = "training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-25 | **v1.9: Amendment H (§24)".encode("utf-8")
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
