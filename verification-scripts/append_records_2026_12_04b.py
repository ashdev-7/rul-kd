import os, sys
ROOT = sys.argv[1]
D = """
### D-056 — Poster wording aligned with the code; live demo script for the project video (2026-12-04)
- **What:**
  - (1) The poster's evaluation bullet now states the rule as `fewer.effect` implements it: a cell helps if the mean RMSE drops by at least max(0.3, sd of the student alone) and the distilled student is better on at least 4 of 5 seeds. The earlier wording ("drops ≥ max(0.3, sd) on ≥ 4 of 5 seeds") read as a large drop on every seed.
  - (2) "so KD adds little" became "so there is little left for KD to add". The full-data distillation effect was measured only in the first experiment, with earlier settings; with the final settings it is an inference from the teacher not being better.
  - (3) `demo/demo.py`: loads the stored FD001 seed-6 runs (teacher T, student D, and student D at 25 % alone and with attention KD from the full-data teacher), predicts on all 100 test engines, and times one CPU prediction. Every RMSE it prints equals `fewer_test_runs.csv` (13.71, 16.22, 23.09, 15.63).
- **Why:** Yash asked that the video plan be coherent with the actual code, outputs, objectives and poster. The demo makes the guideline's "live demo of the working product" something that runs on the real saved models.
- **Status:** Done.
"""
N = """
## N-101 — Video plan checked against the code; poster wording fixed; live demo (2026-12-04)
- **What we did:**
  - Checked every claim of the video outline against the code, `results/` and the poster.
  - Fixed two poster statements (D-056).
  - Wrote and ran `demo/demo.py`.
- **What we found:**
  - The outline's hook ("985 weights predicted as well as 103,489") was false for FD001: student D is 1.34 RMSE worse there, 0.68 better on FD002 and 0.18 worse on FD003.
  - The poster's rule wording did not match `fewer.effect`.
  - The demo reproduces the stored test RMSEs exactly. Live CPU time on the laptop was 1.14 ms (T) and 0.33 ms (D), against the formal 21-round 1.00 / 0.32 ms in `costs.json`.
- **Why this way:** the video must show the actual working product and state nothing the code does not do.
- **Alternatives and why not:** a slideshow of results instead of a live run would not meet the guideline; retraining live takes too long and would not reproduce the reported numbers.
- **When:** 2026-12-04 IST.
- **Where:** `poster/build_poster.js`, `poster/RUL-KD-poster.pptx`/`.pdf`, `demo/demo.py`, decision log D-056.
"""
def append(name, block):
    p = os.path.join(ROOT, name); data = open(p, "rb").read()
    crlf = block.strip("\n").replace("\n", "\r\n").encode("utf-8")
    with open(p, "ab") as f: f.write((b"" if data.endswith(b"\r\n") else b"\r\n") + crlf + b"\r\n")
    out = open(p, "rb").read(); assert out.count(b"\n") == out.count(b"\r\n")
    print("appended", name)
append("decision-log.md", D); append("notes-for-selff.md", N)
