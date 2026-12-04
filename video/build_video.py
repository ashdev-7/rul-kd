"""Build the project demonstration video (guideline order, 7-10 min) as video/RUL-KD-demo-video.mp4.

    python video/make_audio.py                  narration, one WAV per slide (Windows speech voice)
    set RULKD_DATA=<C-MAPSS folder>
    python video/capture_demo.py                real, paced run of demo/demo.py and the poster checker
    python video/make_video_figures.py          charts from results/, cross-checked against the poster
    python video/build_video.py                 slides + demo replay + audio -> MP4

Photos: video/photos/<name>.png|jpg as in PEOPLE; a missing photo shows initials.
Design: white slides, one navy accent, grey text hierarchy, one message headline per slide.
"""
import json
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from narration import SECTIONS, SLIDES  # noqa: E402

BUILD = os.path.join(HERE, "build")
FRAMES, AUDIO, CHARTS = (os.path.join(BUILD, x) for x in ("frames", "audio", "charts"))
OUT = os.path.join(HERE, "RUL-KD-demo-video.mp4")
W, H, SR, M = 1920, 1080, 48000, 120          # frame size, audio rate, side margin

NAVY, INK, BODY, MUTED, RULE, SOFT = (11, 42, 111), (17, 24, 39), (55, 65, 81), (107, 114, 128), (229, 231, 235), (243, 245, 249)
WHITE, ICE = (255, 255, 255), (199, 210, 235)
FD = r"C:\Windows\Fonts"
_F = {"": "segoeui.ttf", "sb": "seguisb.ttf", "b": "segoeuib.ttf", "l": "segoeuil.ttf", "i": "segoeuii.ttf",
      "m": "consola.ttf", "mb": "consolab.ttf"}
F = lambda size, w="": ImageFont.truetype(os.path.join(FD, _F[w]), size)

PEOPLE = [("mentor_manisha_malik", "Dr. Manisha Malik", "Project mentor"),       # mentor first, then team
          ("divyansh_sharma", "Divyansh Sharma", "102303964"), ("yash_tyagi", "Yash Tyagi", "102303683"),
          ("prakul_bajaj", "Prakul Bajaj", "102303863"), ("navya_sharma", "Navya Sharma", "102303850"),
          ("maurya_kandhari", "Maurya Kandhari", "102322038")]
TITLE = "Knowledge Distillation for Compact Transformer-Based Remaining Useful Life (RUL) Prediction"
SECTION_NAMES = {k: v[0] for k, v in SECTIONS.items()}
PAD = {1: (0.25, 0.25), 2: (0.6, 1.0), 3: (0.6, 2.4), 4: (0.6, 1.6), 5: (0.6, 1.4), 7: (0.3, 0.3), 8: (0.6, 2.4)}
FADE = 0.4                                       # crossfade between slides (s)


# ---------------- layout helpers ----------------
def wrap(d, text, font, width):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= width or not cur:
            cur = t
        else:
            out.append(cur)
            cur = w
    return out + ([cur] if cur else [])


def text_block(d, xy, text, font, width, fill=BODY, lh=1.35):
    x, y = xy
    for ln in wrap(d, text, font, width):
        d.text((x, y), ln, font=font, fill=fill)
        y += font.size * lh
    return y


def bullets(d, xy, items, width, size=36, gap=22):
    """items: (bold lead, rest). One style everywhere: small navy square, semibold lead, regular rest."""
    x, y = xy
    fb, fr = F(size, "sb"), F(size)
    for lead, rest in items:
        d.rectangle([x, y + size * 0.5, x + 10, y + size * 0.5 + 10], fill=NAVY)
        tx = cx = x + 34
        for wd, fnt, col in [(w, fb, INK) for w in lead.split()] + [(w, fr, BODY) for w in rest.split()]:
            wl = d.textlength(wd + " ", font=fnt)
            if cx + wl > x + width and cx > tx:
                y += size * 1.35
                cx = tx
            d.text((cx, y), wd, font=fnt, fill=col)
            cx += wl
        y += size * 1.35 + gap
    return y


def slide(sec, headline):
    """White slide: section label, message headline, thin rule, footer."""
    im = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 10], fill=NAVY)
    d.text((M, 62), f"{sec:02d}   {SECTION_NAMES[sec].upper()}", font=F(24, "sb"), fill=MUTED)
    d.text((M, 100), headline, font=F(54, "sb"), fill=NAVY)
    d.line([M, H - 70, W - M, H - 70], fill=RULE, width=2)
    d.text((M, H - 40), "Group 256  ·  Thapar Institute of Engineering and Technology", font=F(22), fill=MUTED,
           anchor="lm")
    d.text((W - M, H - 40), "Knowledge distillation for compact Transformer RUL prediction", font=F(22),
           fill=MUTED, anchor="rm")
    return im, d


def paste_fit(im, path, box, align="c"):
    img = Image.open(path).convert("RGB")
    bw, bh = box[2] - box[0], box[3] - box[1]
    s = min(bw / img.width, bh / img.height, 1.0)
    img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    x = box[0] + (bw - img.width) // 2 if align == "c" else box[0]
    im.paste(img, (x, box[1] + (bh - img.height) // 2))


def node(d, box, title, sub="", strong=False):
    d.rounded_rectangle(box, radius=16, fill=NAVY if strong else WHITE, outline=NAVY, width=3)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    tc, sc = (WHITE, ICE) if strong else (NAVY, BODY)
    if sub:
        d.text((cx, cy - 22), title, font=F(34, "sb"), fill=tc, anchor="mm")
        d.multiline_text((cx, cy + 30), sub, font=F(26), fill=sc, anchor="ma", align="center", spacing=6)
    else:
        d.multiline_text((cx, cy), title, font=F(32, "sb"), fill=tc, anchor="mm", align="center", spacing=8)


def arrow(d, x0, x1, y, label=None):
    d.line([x0, y, x1 - 16, y], fill=MUTED, width=4)
    d.polygon([(x1, y), (x1 - 20, y - 11), (x1 - 20, y + 11)], fill=MUTED)
    if label:
        d.text(((x0 + x1) / 2, y - 26), label, font=F(26, "sb"), fill=NAVY, anchor="mm")


def stat(d, x, y, w, big, small):
    d.text((x, y), big, font=F(64, "sb"), fill=NAVY)
    text_block(d, (x, y + 92), small, F(28), w, fill=BODY, lh=1.3)


# ---------------- slides ----------------
def s_title():
    im = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(im)
    d.text((M, 90), "GROUP 256  ·  CAPSTONE PROJECT", font=F(26, "sb"), fill=ICE)
    y = 150
    for ln in ["Knowledge Distillation for Compact", "Transformer-Based Remaining Useful Life", "(RUL) Prediction"]:
        d.text((M, y), ln, font=F(70, "sb"), fill=WHITE)
        y += 88
    d.text((M, y + 22), "Department of Computer Science and Engineering  ·  Thapar Institute of Engineering and Technology",
           font=F(28), fill=ICE)
    d.line([M, 530, W - M, 530], fill=(39, 66, 135), width=2)
    d.text((M, 575), "MENTOR", font=F(24, "sb"), fill=ICE, anchor="lm")
    mentor, team = PEOPLE[0], [p for p in PEOPLE[1:]]
    avatar(im, d, M + 62, 690, 62, *mentor, name_size=34)           # mentor: same size as before
    d.text((M, 820), "TEAM", font=F(24, "sb"), fill=ICE, anchor="lm")
    cw = (W - 2 * M) / len(team)
    for k, person in enumerate(team):                                # team: 70% of the mentor's size
        avatar(im, d, M + k * cw + 43, 915, 43, *person, name_size=25, gap=16)
    return im


def avatar(im, d, cx, cy, r, slug, name, sub, name_size, gap=22):
    """Round photo (or initials) with the name and second line to its right."""
    ph = next((os.path.join(HERE, "photos", slug + e) for e in (".png", ".jpg", ".jpeg")
               if os.path.exists(os.path.join(HERE, "photos", slug + e))), None)
    box = (int(cx - r), int(cy - r), int(cx + r), int(cy + r))
    if ph:
        img = ImageOps.fit(Image.open(ph).convert("RGB"), (2 * r, 2 * r), Image.LANCZOS, centering=(0.5, 0.35))
        mask = Image.new("L", (2 * r, 2 * r), 0)
        ImageDraw.Draw(mask).ellipse([0, 0, 2 * r - 1, 2 * r - 1], fill=255)
        im.paste(img, box[:2], mask)
    else:
        d.ellipse(box, fill=(39, 66, 135))
        d.text((cx, cy), "".join(p[0] for p in name.replace("Dr. ", "").split()), font=F(int(r * 0.6), "sb"),
               fill=WHITE, anchor="mm")
    d.ellipse([box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3], outline=WHITE, width=2)
    d.text((cx + r + gap, cy - 4), name, font=F(name_size, "sb"), fill=WHITE, anchor="ls")
    d.text((cx + r + gap, cy + 6), sub, font=F(int(name_size * 0.82)), fill=ICE, anchor="lt")


def s_hook():
    im, d = slide(2, "The question behind this project")
    d.text((M, 330), "A model 105× smaller than our Transformer came within", font=F(64, "sb"), fill=INK)
    d.text((M, 420), "1.4 RMSE cycles of it, and beat it on one dataset.", font=F(64, "sb"), fill=INK)
    d.text((M, 580), "So when does a big model actually need to teach a small one?", font=F(52, "i"), fill=NAVY)
    d.text((M, 760), "Test RMSE gap, student D (985 weights) vs teacher T (103,489 weights), mean of 5 seeds;  "
           "+ = student worse, − = student better:", font=F(28), fill=MUTED)
    d.text((M, 805), "FD001 +1.34    FD002 −0.68    FD003 +0.18", font=F(30, "sb"), fill=BODY)
    return im


def s_problem():
    im, d = slide(2, "The problem")
    paste_fit(im, os.path.join(CHARTS, "sensors.png"), (M - 20, 200, 960, 1000))
    bullets(d, (1010, 230), [
        ("Proposal: ", "optimise a Transformer RUL model to cut its size and inference time while keeping its "
                       "accuracy, for resource-constrained use."),
        ("Task: ", "predict remaining useful life, the cycles left before failure, from 14 sensors (NASA C-MAPSS)."),
        ("Tool: ", "knowledge distillation (KD): a small student learns from a large teacher."),
        ("Prior work: ", "most published C-MAPSS KD studies use untuned baselines and few runs, and rarely include "
                         "controls. When KD helps is unclear."),
    ], W - M - 1010, size=32, gap=26)
    return im


def s_who():
    im, d = slide(2, "Who faces it, and why it matters")
    d.text((M, 260), "WHO", font=F(26, "sb"), fill=MUTED)
    bullets(d, (M, 310), [("Maintenance teams ", "who service engines by their condition."),
                          ("Sites with few engines ", "of their own, and so few run-to-failure histories.")], 760, size=40)
    d.line([980, 270, 980, 900], fill=RULE, width=2)
    d.text((1040, 260), "WHY", font=F(26, "sb"), fill=MUTED)
    bullets(d, (1040, 310), [("Unplanned failures ", "are costly and unsafe."),
                             ("A wrong belief about KD ", "wastes compute, or ships a weaker model.")], 760, size=40)
    return im


def s_challenges():
    im, d = slide(3, "Challenges")
    d.text((M, 240), "TECHNICAL", font=F(26, "sb"), fill=MUTED)
    bullets(d, (M, 285), [
        ("No better teacher on full data: ", "it never beat its best student by the pre-set margin, across six "
                                             "follow-up studies (wider search, engine age, FD003)."),
        ("Fair comparison: ", "student alone re-tuned with up to 15 trials, against 8 per distilled version."),
        ("No leakage: ", "split by engine before windows; scale on training engines only; test set read once per "
                         "experiment.")], 1000, size=32, gap=20)
    d.line([1220, 250, 1220, 760], fill=RULE, width=2)
    d.text((1270, 240), "PRACTICAL", font=F(26, "sb"), fill=MUTED)
    bullets(d, (1270, 285), [("GPU budget: ", "Kaggle, 30 GPU-hours per week, 2 sessions at once."),
                             ("Session limit: ", "12 hours; long jobs resumed by run name."),
                             ("Downloads: ", "large results split into chunks.")], W - M - 1270, size=32, gap=20)
    d.line([M, 800, W - M, 800], fill=RULE, width=2)
    for i, (big, small) in enumerate([("2,844", "runs in the final study"), ("18.6", "GPU-hours for that study"),
                                      ("30 h", "Kaggle GPU quota per week")]):
        stat(d, M + i * 560, 830, 480, big, small)
    return im


def s_approach():
    im, d = slide(4, "One Transformer at five sizes, three ways to train")
    rows = [("Model", "Width / layers / heads", "Weights"), ("Teacher T", "64 / 3 / 4", "103,489"),
            ("Student A", "32 / 2 / 4", "18,625"), ("Student B", "16 / 2 / 2", "5,217"),
            ("Student C", "16 / 1 / 2", "2,993"), ("Student D", "8 / 1 / 2", "985")]
    for r, row in enumerate(rows):
        y = 260 + r * 92
        if r == 0:
            d.line([M, y + 62, 880, y + 62], fill=NAVY, width=3)
        elif r < len(rows) - 1:
            d.line([M, y + 70, 880, y + 70], fill=RULE, width=2)
        for k, (t, x) in enumerate(zip(row, (M, 400, 880))):
            d.text((x, y + 30), t, font=F(32 if r else 26, "sb" if (r == 0 or k == 0) else ""),
                   fill=MUTED if r == 0 else (INK if k == 0 else BODY), anchor="rm" if k == 2 else "lm")
    d.text((M, 850), "Students: fewer heads, fewer layers, narrower width.", font=F(28, "i"), fill=MUTED)
    modes = [("Alone", "learns from the labels only.", "MSE(label)"),
             ("Output KD", "also copies the teacher's prediction.", "(1−α)·MSE(label) + α·MSE(teacher)"),
             ("Attention KD", "also copies the teacher's last-layer attention map.", "… + β·KL(attention)")]
    y = 260
    for t, sub, loss in modes:
        d.text((1010, y), t, font=F(40, "sb"), fill=NAVY)
        d.text((1010, y + 62), sub, font=F(30), fill=BODY)
        d.text((1010, y + 108), loss, font=F(28, "m"), fill=MUTED)
        y += 200
    return im


def s_architecture():
    im, d = slide(4, "Scenario: a fleet-trained teacher guides a small student")
    bw, y0 = 470, 290
    xs = [M, (W - bw) / 2, W - M - bw]
    node(d, (xs[0], y0, xs[0] + bw, y0 + 230), "Fleet history", "all training engines\nNASA C-MAPSS")
    node(d, (xs[1], y0, xs[1] + bw, y0 + 230), "Teacher T", "103,489 weights\ntrained on all engines", strong=True)
    node(d, (xs[2], y0, xs[2] + bw, y0 + 230), "Small student", "985 – 18,625 weights\n10 / 25 / 50% of engines")
    arrow(d, xs[0] + bw + 14, xs[1] - 14, y0 + 115)
    arrow(d, xs[1] + bw + 14, xs[2] - 14, y0 + 115, "KD")
    d.text((W / 2, 580), "The teacher's outputs and attention maps guide the student during training.", font=F(30, "i"),
           fill=BODY, anchor="mm")
    d.line([M, 650, W - M, 650], fill=RULE, width=2)
    d.text((M, 690), "TWO CONTROL TEACHERS SEPARATE THE REASONS", font=F(26, "sb"), fill=MUTED)
    bullets(d, (M, 740), [("T_f: ", "the 103k teacher trained on the same few engines as the student."),
                          ("S_full: ", "a teacher of the student's own size, trained on all engines.")], W - 2 * M, size=34)
    return im


def s_stack():
    im, d = slide(4, "Technology stack")
    items = [("Python", "language"), ("PyTorch", "models and training"), ("NumPy, pandas", "data handling"),
             ("scikit-learn", "tree baseline"), ("Matplotlib", "figures"), ("pytest", "120 unit tests"),
             ("Kaggle Tesla T4 GPU", "2,844 runs"), ("Git, GitHub", "code and records")]
    cw, ch = (W - 2 * M - 3 * 40) / 4, 230
    for i, (t, sub) in enumerate(items):
        x, y = M + (i % 4) * (cw + 40), 300 + (i // 4) * (ch + 50)
        d.rounded_rectangle((x, y, x + cw, y + ch), radius=16, fill=SOFT)
        d.rectangle((x, y + 30, x + 6, y + ch - 30), fill=NAVY)
        d.text((x + 40, y + 80), t, font=F(36, "sb"), fill=INK, anchor="lm")
        d.text((x + 40, y + 140), sub, font=F(28), fill=MUTED, anchor="lm")
    return im


def s_innovations():
    im, d = slide(4, "Engineering decisions behind every number")
    items = [("Rule fixed before any run", "A cell helps only if its mean RMSE drops by at least max(0.3, sd) and "
                                           "it is lower on at least 4 of 5 seeds."),
             ("Settings frozen and hash-checked", "before the 5 paired seeds; a changed file stops the run."),
             ("120 unit tests pass", "on a laptop; 4 more need a GPU."),
             ("1,380 test scores re-computed", "independently from the saved models; largest difference 0.0000035.")]
    for i, (t, sub) in enumerate(items):
        x, y = M + (i % 2) * 860, 270 + (i // 2) * 330
        d.text((x, y), f"0{i + 1}", font=F(30, "sb"), fill=MUTED)
        d.text((x, y + 50), t, font=F(40, "sb"), fill=NAVY)
        text_block(d, (x, y + 120), sub, F(32), 760)
    return im


def s_workflow():
    im, d = slide(5, "End-to-end workflow, the same for every model")
    steps = [("Windows", "30 cycles ×\n14 sensors"), ("Train", "teacher T"), ("Train", "students A–D"),
             ("Arms", "alone, output KD,\nattention KD,\ncontrols"), ("Evaluate", "test RMSE;\nsize, FLOPs,\nCPU time")]
    bw, gap = 290, (W - 2 * M - 5 * 290) / 4
    for i, (t, sub) in enumerate(steps):
        x = M + i * (bw + gap)
        node(d, (x, 360, x + bw, 700), t, sub, strong=(i == 3))
        if i < 4:
            arrow(d, x + bw + 10, x + bw + gap - 10, 530)
    d.text((M, 800), "Test engines are held out: the test set is read once per experiment, after validation.",
           font=F(30, "i"), fill=BODY)
    return im


def s_results_full():
    im, d = slide(7, "Small students match the teacher on full data")
    for i, (big, small) in enumerate([("105×", "fewer weights: student D (985) vs teacher T (103,489)"),
                                      ("100×", "fewer FLOPs per prediction"),
                                      ("3.2×", "faster on a CPU (1.00 → 0.32 ms, 1 thread)")]):
        stat(d, M + i * 580, 205, 520, big, small)
    paste_fit(im, os.path.join(CHARTS, "full_data.png"), (M, 400, W - M, 1000))
    return im


def s_results_fewer():
    im, d = slide(7, "With fewer engines, distillation clearly helps")
    paste_fit(im, os.path.join(CHARTS, "fractions.png"), (M, 200, 960, 900))
    paste_fit(im, os.path.join(CHARTS, "helps.png"), (980, 200, W - M, 900))
    d.text((M, 950), "Test set, 5 seeds; a cell = one dataset × one student.  At 25% of engines, FD001: 20.62 → 16.59.  "
           "Engine shares on the left chart are evenly spaced, not to scale.", font=F(24), fill=MUTED)
    return im


def s_conclusion():
    im, d = slide(8, "Conclusion")
    cols = [("KEY TAKEAWAYS", [("Compression ", "costs little accuracy on C-MAPSS."),
                               ("Distillation helps ", "when the teacher has seen more data than the student."),
                               ("Test claims ", "against tuned baselines; our LSTM baseline beat our time-attention "
                                                "Transformer on FD001.")]),
            ("FUTURE SCOPE", [("Widen ", "the student-alone search."), ("Try ", "our most accurate model family."),
                              ("Add ", "FD004 and N-CMAPSS."), ("Measure ", "on an embedded board.")]),
            ("ACKNOWLEDGEMENTS", [("Dr. Manisha Malik, ", "our mentor."), ("CSED, ", "Thapar Institute."),
                                  ("NASA ", "for the C-MAPSS data."), ("Kaggle ", "for GPU time.")])]
    cw = (W - 2 * M - 2 * 60) / 3
    for i, (t, items) in enumerate(cols):
        x = M + i * (cw + 60)
        if i:
            d.line([x - 30, 260, x - 30, 940], fill=RULE, width=2)
        d.text((x, 250), t, font=F(26, "sb"), fill=MUTED)
        bullets(d, (x, 300), items, cw - 10, size=32, gap=22)
    return im


SLIDE_FUNCS = {"title": s_title, "hook": s_hook, "problem": s_problem, "who": s_who, "challenges": s_challenges,
               "approach": s_approach, "architecture": s_architecture, "stack": s_stack,
               "innovations": s_innovations, "workflow": s_workflow, "results_full": s_results_full,
               "results_fewer": s_results_fewer, "conclusion": s_conclusion}


# ---------------- live demo replay ----------------
def term_frame(lines, cursor_line=None, caption=""):
    im, d = slide(6, "Live demo: the trained models on real test engines")
    box = (M, 200, W - M, 960)
    d.rounded_rectangle(box, radius=14, fill=(17, 24, 39))
    fm, fmb = F(24, "m"), F(24, "mb")
    lh, top, maxl, x0 = 30, box[1] + 30, 24, box[0] + 36
    shown = lines[-maxl:]
    for i, (kind, text) in enumerate(shown):
        y = top + i * lh
        if kind == "cmd":
            d.text((x0, y), "rul-kd> ", font=fmb, fill=(156, 163, 175))
            d.text((x0 + d.textlength("rul-kd> ", font=fmb), y), text, font=fmb, fill=WHITE)
        else:
            head = text.startswith("[")
            d.text((x0, y), text, font=fmb if head else fm, fill=WHITE if head else (209, 213, 219))
    if cursor_line is not None:
        y = top + min(len(shown) - 1, maxl - 1) * lh
        x = x0 + d.textlength("rul-kd> " + cursor_line, font=fmb)
        d.rectangle((x + 2, y + 3, x + 13, y + 26), fill=(209, 213, 219))
    d.text((W / 2, 990), caption, font=F(22, "i"), fill=MUTED, anchor="mm")
    return im


def demo_timeline():
    """(frames as (image, start)), audio cues (wav, start) and total length (s) for section 6."""
    log = json.load(open(os.path.join(BUILD, "demo_log.json"), encoding="utf-8"))
    cap = f"Recorded from a live run of demo/demo.py and poster/check_poster_numbers.py on {log['recorded'][:10]}"
    events, cues, shown = [], [("6_demo_intro.wav", 0.2)], []

    def snap(at, cursor=None):
        events.append((term_frame(list(shown), cursor, cap), at))

    t = 0.8
    for run in log["runs"]:
        cmd = run["command"]
        shown.append(("cmd", ""))
        for k in range(0, len(cmd) + 1, 3):
            shown[-1] = ("cmd", cmd[:k])
            snap(t, cmd[:k])
            t += 0.07
        shown[-1] = ("cmd", cmd)
        snap(t, cmd)
        t0 = t + 0.4
        for ln in run["lines"]:
            txt = ln["text"]
            while len(txt) > 112:                    # wrap long lines, as a terminal does
                shown.append(("out", txt[:112]))
                txt = txt[112:]
            shown.append(("out", txt))
            snap(t0 + ln["t"])
            for key, wav in (("[1]", 1), ("[2]", 2), ("[3]", 3), ("numbers on the poster", 4)):
                if ln["text"].startswith(key):
                    cues.append((f"6_demo_step{wav}.wav", t0 + ln["t"] + 0.3))
        t = t0 + run["seconds"] + 0.8
    end = max(max(c[1] + wav_seconds(c[0]) for c in cues) + 2.5, 92.0)   # guideline: 1.5-2 min
    events.sort(key=lambda e: e[1])
    for a, b in zip(cues, cues[1:]):                 # narration never overlaps
        assert a[1] + wav_seconds(a[0]) <= b[1] + 0.05, (a, b)
    return events, cues, end


# ---------------- audio ----------------
def wav_seconds(name):
    with wave.open(os.path.join(AUDIO, name)) as w:
        return w.getnframes() / w.getframerate()


def wav_pcm(name):
    with wave.open(os.path.join(AUDIO, name)) as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def main():
    os.makedirs(FRAMES, exist_ok=True)
    for f in os.listdir(FRAMES):
        os.remove(os.path.join(FRAMES, f))
    concat, track, t, sec_time = [], [], 0.0, {}
    last = {"img": None}

    def add_frame(img, dur, fade_in=False):
        nonlocal t
        if fade_in and last["img"] is not None and dur > FADE + 0.2:
            for k in range(1, 7):                        # crossfade from the previous slide
                _save(Image.blend(last["img"], img, k / 7), FADE / 6)
            dur -= FADE
        _save(img, dur)
        last["img"] = img

    def _save(img, dur):
        nonlocal t
        p = os.path.join(FRAMES, f"f{len(concat):05d}.png")
        img.save(p)
        concat.append((p, dur))
        t += dur

    for sec in range(1, 9):
        start = t
        if sec == 6:
            events, cues, end = demo_timeline()
            for i, ((img, at), nxt) in enumerate(zip(events, events[1:] + [(None, end)])):
                add_frame(img, max(nxt[1] - at, 0.04), fade_in=(i == 0))
            for name, at in cues:
                track.append((name, start + at))
            t = start + end
        else:
            for s_, sid, _ in SLIDES:
                if s_ != sec:
                    continue
                pre, post = PAD[sec]
                dur = pre + wav_seconds(f"{sec}_{sid}.wav") + post
                track.append((f"{sec}_{sid}.wav", t + pre))
                add_frame(SLIDE_FUNCS[sid](), dur, fade_in=True)
        sec_time[sec] = t - start
    pcm = np.zeros(int(t * SR) + SR, dtype=np.int32)
    for name, at in track:
        a = wav_pcm(name)
        i = int(at * SR)
        pcm[i:i + len(a)] += a
    apath = os.path.join(BUILD, "narration_full.wav")
    with wave.open(apath, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes(np.clip(pcm, -32768, 32767).astype(np.int16).tobytes())
    lst = os.path.join(BUILD, "frames.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for p, dur in concat:
            f.write(f"file '{p.replace(os.sep, '/')}'\nduration {dur:.3f}\n")
        f.write(f"file '{concat[-1][0].replace(os.sep, '/')}'\n")
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", lst, "-i", apath, "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-preset", "medium",
                    "-crf", "18", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "160k", "-t", f"{t:.2f}", "-movflags", "+faststart", OUT + ".tmp.mp4"],
                   check=True)
    try:
        os.replace(OUT + ".tmp.mp4", OUT)
        print("written", OUT)
    except PermissionError:                                   # old file open in a player
        os.replace(OUT + ".tmp.mp4", OUT[:-4] + "-new.mp4")
        print("old video is open elsewhere; written", OUT[:-4] + "-new.mp4")
    for sec, (name, lo, hi) in SECTIONS.items():
        ok = (lo <= sec_time[sec] <= hi) if lo else sec_time[sec] <= hi
        print(f"  {sec} {name:24s} {sec_time[sec]:6.1f} s   limit {lo}-{hi} s   {'OK' if ok else 'OUT OF LIMIT'}")
    print(f"  total {t / 60:.2f} min (limit 7-10)")


if __name__ == "__main__":
    main()
