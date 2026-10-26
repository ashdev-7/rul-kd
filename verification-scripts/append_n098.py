N = """### N-098 — Handoff written; results committed on a branch
- **What we did:** committed everything up to the §25 test read and `results-26-10-2026.md` on branch `results-2026-10-26` (commit `14f4bb5`; not merged, not pushed; the proposal PDF left out); wrote `handoff-2026-10-26.md` (state, file map, story, what is left, Kaggle facts, traps, working rules); copied the 53 check scripts from the temporary session scratchpad into `verification-scripts/` (the verification record cites them as `scratchpad/<name>`).
- **Next:** Yash decides: write-up of the report, merge and push.
- **When:** 2026-10-26 IST. **Where:** `handoff-2026-10-26.md`; `verification-scripts/`.
"""
b = open("notes-for-selff.md", "rb").read()
assert b.endswith(b"\r\n")
open("notes-for-selff.md", "wb").write(b + N.replace("\n", "\r\n").encode("utf-8"))
b = open("notes-for-selff.md", "rb").read()
print(b.count(b"\r\n"), b.count(b"\n"))
