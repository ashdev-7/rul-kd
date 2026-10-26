V = """### 8.22 §23 harness — checks before the §23 GPU run (2026-10-25, local CPU)

| Check | Result |
|---|---|
| Code changes | `data.EXPECTED` gains FD003 (24,720 / 100; 16,596 / 100; 1 regime), nothing else in `data.py`; `teacher_search.confirm_cfgs`/`plan_names` and `teacher_extend.trial_names`/`confirm_cfgs` take an optional subset list (default = the current one); new `rulkd/fd003.py` (search → extension → age arm, own frozen files with SHA-256, report through the unchanged `teacher_report.decide`, `age_control.decide`, `teacher_age.teacher_gain`); builder: `teacher_age` and `fd003` modules. No change to `model.py`, `train.py`, `grid.py`, `age_control.py`, `teacher_age.py`, `teacher_report.py`, `teacher_extend_report.py` (compared with the snapshot taken before §23) ✓ |
| FD001/FD002 unchanged (`scratchpad/equiv_s23.py`, before/after pickles) | §19 plan and confirmation configs, §20 trials, confirmation configs, extension runs and table, §21 and §22 run tables, expected names and the §20–§22 decisions: identical under the old and the new code ✓ |
| Unit tests 57–62 | FD003 loads with the asserted counts and seed-0 windows (18,471 / 4,349); default-argument plans unchanged; plan 95 search names, 25 age names, 145 in total when no setting changes, all FD003 and disjoint from FD001/FD002; frozen round trip and tamper refusal; §23.4 decisions on synthetic data; no test-file access ✓ |
| Full suite (CPU) | "105 passed, 4 skipped in 79.80s"; the 4 skipped are the GPU-only tests ✓ |
| CPU rehearsal (`scratchpad/rehearse_fd003.py`, 1 epoch, patience 1, empty folder; `results/` untouched) | first attempt stopped by Claude Code for low memory after 127 runs (search frozen, extension under way), as the §19 and §20 rehearsals were (§8.14, §8.16); resumed by run name on Yash's "continue" in two foreground chunks of at most 9.5 minutes (the first ended by the chunk timeout; the resume re-ran nothing finished: the `.json` is written last, through a temporary file and `os.replace`, and every one of the 127 had its `.pt`, none a `.tmp`); runs on disk 245 = planned 245; restart "done: 0 new runs"; report written ✓ |
| Independent re-derivation (`scratchpad/check_fd003_independent.py`, no `rulkd` import) on the rehearsal | search choice = frozen step 1; extension = frozen step 2 and all 25 ladder steps equal; 245 planned, 0 missing, 0 unplanned, no budget or cfg problems; the three §19.5 rows (seeds 1–5 step 1; G; H) equal the report. The first pass counted 244 / 1 missing / 2 unplanned: a fault in the checker, which built `A`'s step-2 weight-decay candidates from its final setting (noise 0.2) instead of the step-1 choice (noise None); corrected in the checker, no code change ✓ |
| Time guard (`scratchpad/guard_fd003.py`, 1 epoch, fresh folder, 0.006 h) | stops before a new run; no frozen file, no report, no `.tmp`; the restart skips the finished run and adds the next ✓ |
| Notebook `code/kaggle/rulkd-fd003-1` | 21 embedded files identical to local code (empty `__init__.py` written as `# empty module`); run cell `python -m rulkd.fd003 --out results --max-hours 11`; `RUN_TEST = False`; private, GPU, no internet, `behrad3d/nasa-cmaps`, no kernel source (the chain starts from an empty folder, as rehearsed) ✓ |

Rehearsal numbers come from 1-epoch runs and carry no information about §23's outcome (they exercised both G2 and H1 paths). Known and accepted: `fd003._freeze` writes the frozen file and then its `.sha256` without a temporary file, as the §19 writer does; a kill between the two makes the next start fail at the hash assertion, never use an unchecked setting.
"""
ROW = ("| 2026-10-25 | Harness for §23, before any §23 run; no rule changed. `data.EXPECTED` FD003 row, optional subset "
       "argument in the §19/§20 plan functions (defaults unchanged: checked against the code before §23), "
       "`rulkd/fd003.py`, builder entries, unit tests 57–62; no change to the training code | §23.7 |")
N = """### N-089 — §23 built, checked and pushed
- **What we did:** resumed the FD003 rehearsal on Yash's "continue" (stopped for low memory at 127 runs, as the §19 and §20 rehearsals had been; resumed by run name, now in bounded foreground chunks so a kill cannot lose more than one run); independent re-derivation; full suite; time-guard check; built and checked the notebook `rulkd-fd003-1`; pushed.
- **What we found:** 245 = 245 planned, restart adds 0, every §23.4 number re-derived; one fault in my own checker (plan accounting for `A`'s search), corrected; 105 passed / 4 GPU-only skipped. Details: verification §8.22.
- **Next:** wait for the run (about 3 GPU-hours), download, check, import, report G/H.
- **When:** 2026-10-25 IST. **Where:** `verification-record.md` §8.22; `code/kaggle/rulkd-fd003-1`.
"""


def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


p = "training-protocol.md"
b = open(p, "rb").read()
key = "| 2026-10-25 | **v1.8: Amendment G (§23)".encode("utf-8")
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
