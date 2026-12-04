import os, sys
ROOT = sys.argv[1]
D = """
### D-059 — Video narration re-voiced with ElevenLabs "Abhi" (Indian English) (2026-12-05)
- **What:** narration replaced by an Indian-English voice, as the team asked: ElevenLabs "Abhi - Natural, Clear and Intelligent", Multilingual v2, speed 1.0, stability 50%, similarity 75%, style 0, speaker boost on.
- **How:**
  - The text is `video/narration_elevenlabs.py`: the same audited claims as D-058, worded for natural speech. Section 7 was shortened by four words, with no claim changed.
  - Free ElevenLabs accounts cannot use library voices through the API (HTTP 402, `paid_plan_required`). Yash therefore generated the 18 clips on the website from a copy-button sheet (`video/make_clip_sheet.py`), and `video/import_clips.py` imports them, trimming silence to 0.10 s.
- **Checks:**
  - Clip order and lengths were checked against the text; the overall pace is 2.32 words per second.
  - A local speech-to-text pass (faster-whisper small.en, in a scratch environment) found every clip complete, apart from digit/word formatting and five doubtful spots.
  - Yash listened to those five and confirmed them correct; the larger-model re-check was stopped by Claude Code for low system memory and not re-run.
  - The live demo was re-captured with pauses matched to the new clips: every RMSE equals the stored result; T 0.75 ms vs D 0.23 ms on that run.
- **Result:** 8.01 min. Sections 9.4 / 83.4 / 52.3 / 105.3 / 34.2 / 92.0 / 59.7 / 44.3 s, all within limits. Section 7 gaps cut to 0.3 s each to stay under 60 s.
- **Status:** Done, pending four team photos. The Windows-voice clips are kept in `video/build/audio_zira`.
"""
N = """
## N-104 — ElevenLabs narration (2026-12-05)
- **What we did:** re-voiced the video in Indian English using ElevenLabs (free plan, 10,000 credits; the 18 clips cost about 6,300).
- **What we found:**
  - Free accounts get HTTP 402 for library voices through the API, so the clips were made on the website.
  - The key first lacked read permissions; Yash enabled them.
  - Speech-to-text flagged five doubtful spots; Yash listened and confirmed all of them correct.
- **Why this way:** an Indian voice for a North Indian team, with no paid plan; a paid plan was offered and declined in favour of the website route.
- **To do:** delete or rotate the API key, which was pasted into the chat. Check ElevenLabs' free-plan attribution terms. Add the four photos, then rebuild with `python video/build_video.py` (the audio is already in `video/build/audio`).
- **When:** 2026-12-05 IST.
- **Where:** `video/narration_elevenlabs.py`, `make_clip_sheet.py`, `import_clips.py`, `build_video.py` (section 7 padding).
"""
def append(name, block):
    p = os.path.join(ROOT, name); data = open(p, "rb").read()
    crlf = block.strip("\n").replace("\n", "\r\n").encode("utf-8")
    with open(p, "ab") as f: f.write((b"" if data.endswith(b"\r\n") else b"\r\n") + crlf + b"\r\n")
    out = open(p, "rb").read(); assert out.count(b"\n") == out.count(b"\r\n")
    print("appended", name)
append("decision-log.md", D); append("notes-for-selff.md", N)
