"""Append the 2026-12-03/04 review and poster records (CRLF, byte level)."""
import os
import sys

ROOT = sys.argv[1]

DECISION = """
### D-055 — External-style review, A3 poster, and corrections to the public records (2026-12-03/04)
- **What:** (1) A referee-style review of the whole study: `review-2026-12-03.md`, three rounds; round 3 is a line-by-line read of the code behind every reported number. (2) The capstone poster, rebuilt in the team's own format (`poster/old_poster.png`), sized for A3 printing, with every figure generated from `results/` by `poster/make_poster_figures.py` and every number in its text checked by `poster/check_poster_numbers.py`. (3) Public records corrected: `README.md` rewritten for §19–§25 and FD003; `paper/draft.md` marked as superseded; `results-26-10-2026.md` changed from "never made a student worse" to "never rated hurts", naming the one cell whose mean was worse (FD001, 10 %, `C`, `kd_attn`: 24.61 → 24.81, inside the margin).
- **Why:** Yash asked for a review at the level of a strong venue and for a poster with no false or untested statement, for a national-level panel and A3 printing.
- **Main review findings (no coding bug found):**
  - 25 of the 26 student-alone settings chosen by the §25 search sit at a grid edge; 12 have weight decay and noise both at their maximum. The baseline at each fraction is therefore not bracketed. Untested.
  - Students trained on fewer engines still tune and early-stop on 20 / 52 / 20 labelled validation engines.
  - Validation and test score different mixes: 33–45 % of validation windows sit at the 125 cap, against 11–22 % of test engines.
  - `T_f` is often no more accurate than its students, so the data control does not isolate "more engines" from "a better teacher".
- **Poster decisions:**
  - The team's format was kept.
  - Three of the four Outcomes charts were kept, as the team asked; the controls chart was dropped and its result stated in the text.
  - Removed as false or untested: "teacher-free controls", "NASA score", "the tree beat every Transformer" (`SD` at window 60 scored 12.34 on FD001), "Transformers are too large for edge processors", and "an LSTM beat the best Transformer" (`SD` at window 30 scored 12.78 on FD001).
- **Status:** Done. The checks are in the verification record (§8.29).
"""

VERIFY = """
### 8.29 Review and poster re-checks (2026-12-04)

| Check | Result |
|---|---|
| Data | The local data folder named in the handoff no longer existed. `behrad3d/nasa-cmaps` was downloaded again into the scratchpad; FD003 file sizes equal §23.2 (4,213,862 / 2,826,651 / 428 bytes) ✓ |
| Unit tests | `pytest code/tests/test_protocol.py` with that data: 120 passed, 4 skipped (GPU-only) ✓ |
| Independent test re-score | All 1,380 §25 test runs re-scored from their saved weights. Split, scaling, windowing and scoring were re-implemented from the protocol text, without importing `rulkd.data`. Largest difference from `fewer_test_runs.csv`: 3.5e-6 RMSE; none above 1e-3 ✓. This re-read of the test files changed no choice or verdict; it checks reproducibility only |
| Code read | `model.py`, `train.py`, `data.py`, `fewer.py`, `fewer_test.py`, `teacher_search.py`, `teacher_extend.py`, `fd003.py`, `grid.py`, `report.py` and `costs.py` were read line by line. Parameter and FLOP formulas match the modules; the teacher is frozen during distillation; seed 0 never enters a confirmation run; frozen files are hash-checked. No bug found |
| Poster numbers | `poster/check_poster_numbers.py` recomputes every number in the poster text from `results/`: 0 untraced, 0 problems ✓ |
| Poster file | `validate.py` (pptx skill): all validations passed. Rendered through PowerPoint and inspected after every change; no overlap or overflow in the final render ✓ |
"""

NOTE = """
## N-100 — External-style review, A3 poster, corrected public records (2026-12-03/04)
- **What we did:**
  - Reviewed the whole study as a referee would, in three rounds (`review-2026-12-03.md`); round 3 read the code line by line.
  - Rebuilt the capstone poster in the team's format, sized for A3 printing (`poster/`).
  - Corrected `README.md`, `paper/draft.md` (marked superseded) and one sentence of `results-26-10-2026.md`.
- **What we found:**
  - The numbers are right: 120 unit tests pass, and all 1,380 test scores reproduce from the saved weights with independently written preprocessing (largest difference 3.5e-6).
  - No coding bug.
  - The weaknesses are methodological. 25 of 26 student-alone settings at each fraction sit at a grid edge (baseline not bracketed). Few-engine students tune on 20 labelled validation engines. Validation and test score different mixes (33–45 % of windows at the cap against 11–22 % of test engines). The data control is confounded with teacher accuracy.
  - The main finding (distillation helps when the teacher has seen more data) is a careful confirmation, not a discovery.
  - Several poster statements were false or untested, and were removed (listed in D-055).
- **Why this way:** the panel will review the poster closely and it is printed on A3. Every statement must trace to a result file, and every font must be readable at A3 (body 12 pt, captions 9.6 pt, chart text 8–9 pt).
- **Alternatives and why not:**
  - Keeping the 40 × 30 in layout would print body text at about 10 pt and chart labels at about 7 pt on A3.
  - Keeping all four Outcomes charts goes against the team's request (keep 3 of 4).
  - Running new experiments, such as the baseline ladder extension at each fraction, needs GPU quota and time before the presentation. It is listed as the first follow-up instead.
- **When:** 2026-12-03 to 2026-12-04 IST.
- **Where:** `review-2026-12-03.md`; `poster/` (`RUL-KD-poster.pptx`, `.pdf`, `build_poster.js`, `make_poster_figures.py`, `check_poster_numbers.py`, figures); `README.md`; `paper/draft.md`; `results-26-10-2026.md`; decision log D-055; verification record §8.29.
"""


def append(name, block):
    path = os.path.join(ROOT, name)
    with open(path, "rb") as f:
        data = f.read()
    assert b"\r\n" in data
    crlf = block.strip("\n").replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
    sep = b"" if data.endswith(b"\r\n") else b"\r\n"
    with open(path, "ab") as f:
        f.write(sep + crlf + b"\r\n")
    with open(path, "rb") as f:
        out = f.read()
    assert out.count(b"\n") == out.count(b"\r\n"), name + ": bare LF found"
    print("appended", name)


append("decision-log.md", DECISION)
append("verification-record.md", VERIFY)
append("notes-for-selff.md", NOTE)
