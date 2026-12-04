import os, sys
ROOT = sys.argv[1]
D = """
### D-057 — Project demonstration video built (2026-12-04)
- **What:** `video/RUL-KD-demo-video.mp4`: 7 min 22 s, 1920 × 1080, in the guideline's eight sections, each inside its time limit.
  - The narration (`video/narration.py`) is spoken by the Windows Zira voice.
  - The slides are drawn by `video/build_video.py` from verified content and the poster figures.
  - The live demo section replays a real, paced run of `demo/demo.py --pause …` and `poster/check_poster_numbers.py`, captured line by line with timestamps (`video/capture_demo.py`). Every RMSE shown equals the stored result.
  - Live CPU timings vary with machine load (1.09–1.63 ms for T, 0.32–0.47 ms for D across runs), so the narration states the stable ratio ("about three times faster") instead of absolute times.
- **Not done / pending:** photos of four team members (initials placeholders; rebuild once the files are in `video/photos/`). Photos and video outputs are git-ignored.
- **Status:** Done, pending photos.
"""
N = """
## N-102 — Demonstration video (2026-12-04)
- **What we did:** built the video end to end. Narration was generated from the verified outline; the demo was run for real with pauses taken from the narration lengths; the slides were drawn in the poster's style; everything was assembled with ffmpeg.
- **What we found:**
  - The full unit-test run takes about 67 s with data loaded, too long for the demo slot. The demo therefore runs the poster number checker, and the 120 passing tests are stated in section 4 instead of being shown partially.
  - The first narration quoted absolute CPU times that did not match a later run; it now states the ratio.
- **Why this way:** Yash had no time to record; the guideline asks for a live demo of the working product. A paced real run keeps the program's own timing and outputs.
- **Alternatives and why not:**
  - A desktop screen capture would interrupt Yash's machine and depends on console fonts and window placement.
  - A slideshow of results only would not satisfy the guideline's live demo requirement.
- **When:** 2026-12-04 IST.
- **Where:** `video/` (`narration.py`, `make_audio.py`, `capture_demo.py`, `build_video.py`), `demo/demo.py` (new `--pause` option), `.gitignore`.
"""
def append(name, block):
    p = os.path.join(ROOT, name); data = open(p, "rb").read()
    crlf = block.strip("\n").replace("\n", "\r\n").encode("utf-8")
    with open(p, "ab") as f: f.write((b"" if data.endswith(b"\r\n") else b"\r\n") + crlf + b"\r\n")
    out = open(p, "rb").read(); assert out.count(b"\n") == out.count(b"\r\n")
    print("appended", name)
append("decision-log.md", D); append("notes-for-selff.md", N)
