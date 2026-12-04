import os, sys
ROOT = sys.argv[1]
D = """
### D-058 — Video audited against results and redesigned (2026-12-04)
- **What:** Yash asked for exact coherence with results, methodology and problem statement, and a more professional look. The narration was audited line by line, and four statements were corrected:
  1. The proposal's problem statement (cut size and inference time, keep accuracy, for resource-constrained use) is now stated in section 2.
  2. The workflow no longer says cost is measured on the test engines; cost comes from `costs.py`.
  3. Results no longer say "across five seeds" for size and speed, which are model properties.
  4. The checker claim is narrowed to "every number in our poster's text".
- **Design:** white slides, one navy accent, grey hierarchy, one message headline per slide, crossfades, and the same bullet style everywhere.
- **Charts:** re-drawn by `video/make_video_figures.py`. Every plotted value is recomputed from `results/` and asserted equal to `poster/poster_numbers.json` (the script stops on any mismatch). Cost ratios checked against `costs.json`: 105.06× weights, 100.27× FLOPs, 3.16× CPU (stated as 3.2×).
- **Result:** 7.71 min, all eight sections inside the guideline limits.
- **Status:** Done, pending four team photos.
"""
N = """
## N-103 — Video audit and redesign (2026-12-04)
- **What we did:** re-checked every spoken and on-screen claim against `results/`, the protocol, the proposal and the code; fixed the four over-reaching or missing statements (D-058); rebuilt the slides in a single-accent design; replaced the poster figure crops with charts drawn for 1080p from the result files.
- **What we found:** the earlier narration put size and speed "across five seeds", and said cost was measured on the test engines. Neither matches how `costs.py` works.
- **When:** 2026-12-04 IST.
- **Where:** `video/narration.py`, `video/build_video.py`, `video/make_video_figures.py`.
"""
def append(name, block):
    p = os.path.join(ROOT, name); data = open(p, "rb").read()
    crlf = block.strip("\n").replace("\n", "\r\n").encode("utf-8")
    with open(p, "ab") as f: f.write((b"" if data.endswith(b"\r\n") else b"\r\n") + crlf + b"\r\n")
    out = open(p, "rb").read(); assert out.count(b"\n") == out.count(b"\r\n")
    print("appended", name)
append("decision-log.md", D); append("notes-for-selff.md", N)
