"""Write the ElevenLabs clip sheet: one copy button per clip, text taken verbatim from narration_elevenlabs.py.

    python video/make_clip_sheet.py      -> video/build/eleven/clips.html and clips.txt

Free ElevenLabs accounts cannot use library voices through the API, so the clips are made on the website
(Text to Speech) and downloaded in order; video/import_clips.py then picks them up.
"""
import html
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from narration import SECTIONS  # noqa: E402
from narration_elevenlabs import SLIDES  # noqa: E402

OUT = os.path.join(HERE, "build", "eleven")
os.makedirs(OUT, exist_ok=True)
total = sum(len(t) for *_, t in SLIDES)

cards = []
for i, (sec, sid, text) in enumerate(SLIDES, 1):
    cards.append(f"""
<div class="card" id="c{i}">
  <div class="head"><span class="num">{i:02d} / {len(SLIDES)}</span>
    <span class="sec">Section {sec} · {html.escape(SECTIONS[sec][0])}</span>
    <span class="chars">{len(text)} characters</span></div>
  <p class="text" id="t{i}">{html.escape(text)}</p>
  <button onclick="cp({i})">Copy text</button> <label><input type="checkbox"> downloaded</label>
</div>""")

page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>RUL-KD narration clips</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:900px;margin:30px auto;color:#1f2937;padding:0 16px}}
h1{{color:#0b2a6f;font-size:26px}} .steps{{background:#f3f5f9;padding:14px 22px;border-radius:10px;line-height:1.6}}
.card{{border:1px solid #e5e7eb;border-radius:10px;padding:14px 18px;margin:14px 0}}
.card.done{{background:#f0fdf4;border-color:#86efac}}
.head{{display:flex;gap:18px;font-size:14px;color:#6b7280}} .num{{font-weight:700;color:#0b2a6f}}
.chars{{margin-left:auto}} .text{{font-size:17px;line-height:1.55}}
button{{background:#0b2a6f;color:#fff;border:0;border-radius:6px;padding:8px 16px;font-size:15px;cursor:pointer}}
</style></head><body>
<h1>RUL-KD video narration: {len(SLIDES)} clips, {total:,} characters</h1>
<div class="steps"><b>Once, before clip 01</b> (elevenlabs.io &rarr; Text to Speech):<br>
&bull; Voice: <b>Abhi - Natural, Clear and Intelligent</b><br>
&bull; Model: <b>Eleven Multilingual v2</b><br>
&bull; Settings: Speed <b>1.0</b> &middot; Stability <b>50%</b> &middot; Similarity <b>75%</b> &middot;
Style exaggeration <b>0</b> &middot; Speaker boost <b>on</b>. Do not change them between clips.<br><br>
<b>For each clip, in order 01 &rarr; {len(SLIDES)}:</b> Copy text &rarr; paste (replace everything in the box)
&rarr; Generate &rarr; Download &rarr; tick "downloaded".<br>
&bull; Do them <b>in order</b> and download each one <b>right after</b> generating it; no renaming needed.<br>
&bull; If a clip sounds wrong (a mispronounced word, a glitch), regenerate that clip before moving on and download
only the good one.<br>&bull; When all {len(SLIDES)} are downloaded, tell Claude: "clips done".</div>
{''.join(cards)}
<script>
function cp(i){{navigator.clipboard.writeText(document.getElementById('t'+i).innerText);
 document.getElementById('c'+i).classList.add('done');}}
</script></body></html>"""
open(os.path.join(OUT, "clips.html"), "w", encoding="utf-8").write(page)
with open(os.path.join(OUT, "clips.txt"), "w", encoding="utf-8") as f:
    for i, (sec, sid, text) in enumerate(SLIDES, 1):
        f.write(f"--- clip {i:02d}  ({sec}_{sid}, {len(text)} chars) ---\n{text}\n\n")
print(f"{len(SLIDES)} clips, {total} characters ->", os.path.join(OUT, "clips.html"))
