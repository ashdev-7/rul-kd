"""Patch the wrong statements on slides 11, 14 and 15 of the final presentation (numbers from results/)."""
import re
import sys
import pymupdf as f

src, dst = sys.argv[1], sys.argv[2]
d = f.open(src)
NAVY, WHITE, PALE, GREY = (0x1d / 255, 0x26 / 255, 0x61 / 255), (1, 1, 1), (0xca / 255, 0xdc / 255, 0xfc / 255), (0x44 / 255, 0x47 / 255, 0x5a / 255)
CORAL = (0.9765, 0.3804, 0.4039)
FONT = "C:/Windows/Fonts/calibri.ttf"


def wipe(page, rect, fill):
    page.add_redact_annot(f.Rect(rect), fill=fill)
    page.apply_redactions(images=f.PDF_REDACT_IMAGE_NONE, graphics=f.PDF_REDACT_LINE_ART_NONE)


def text(page, rect, s, size, color, lh=1.38):
    page.insert_font(fontname="cal", fontfile=FONT)
    s = re.sub(r"(\d+) / (\d+) / (\d+)", lambda m: " / ".join(m.groups()), s)
    rc = page.insert_textbox(f.Rect(rect), s, fontname="cal", fontsize=size, color=color, lineheight=lh)
    assert rc >= 0, (page.number + 1, s[:40], rc)
    return rc


# ---- slide 11: say which experiment the graphs come from
p = d[10]
wipe(p, (765, 576, 1360, 700), NAVY)
text(p, (770, 580, 1355, 724),
     "Main grid (window 30, 10 seeds), before the teacher's widened search: the smallest student D was more "
     "accurate than teacher T (FD001 15.90 vs 17.01, FD002 14.30 vs 17.55), with 105 times fewer weights and "
     "3.2 times lower CPU time.", 20, PALE)


# ---- other slides: one phrase each, background colour taken from the slide itself
def bg(page, rect):
    pm = page.get_pixmap(dpi=72, clip=f.Rect(rect))
    from collections import Counter
    c = Counter(pm.pixel(x, y) for x in range(0, pm.width, 3) for y in range(0, pm.height, 3)).most_common(1)[0][0]
    return tuple(v / 255 for v in c)


CAL = f.Font(fontfile=FONT)


def swap(pn, rect, x0, y0, new, size, color, right, max_lines):
    """Wipe rect, then set `new` line by line at the original first-line position and pitch (1.18 x size)."""
    page = d[pn - 1]
    wipe(page, rect, bg(page, rect))
    page.insert_font(fontname="cx", fontfile=FONT)
    lines, cur = [], ""
    for w in new.split(" "):
        t = (cur + " " + w).strip()
        if CAL.text_length(t, fontsize=size) <= right - x0:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    assert len(lines) <= max_lines, (pn, lines)
    for i, ln in enumerate(lines):
        page.insert_text((x0, y0 + 0.75 * size + i * 1.18 * size), ln, fontname="cx", fontsize=size, color=color)


G = GREY
swap(3, (133, 535, 840, 601), 135, 538, "Large Transformers need more weights, FLOPs and CPU time, which matters "
     "on low-cost embedded processors", 28, G, 900, 2)
swap(3, (133, 634, 840, 700), 135, 637, "Knowledge Distillation: a smaller student learns from a larger teacher, "
     "aiming to keep accuracy at lower cost", 28, G, 900, 2)
swap(4, (798, 258, 1340, 287), 800, 261, "Estimates remaining cycles before failure", 24, WHITE, 1350, 1)
swap(4, (798, 458, 1340, 515), 800, 461, "Small models for constrained hardware: 985 weights, 0.32 ms per "
     "window on one CPU thread", 24, WHITE, 1350, 2)
swap(6, (452, 597, 1300, 663), 454, 600, "Uses Transformer-to-Transformer distillation with feature and "
     "patch-embedding alignment (semantic segmentation).", 28, G, 1360, 2)
swap(8, (974, 297, 1350, 341), 976, 300, "Validation, sensor selection, per-regime normalization, 30-cycle "
     "windowing", 18, G, 1360, 2)
swap(9, (614, 487, 800, 511), 616, 489, "Gradient-boosted tree", 20, G, 800, 1)
swap(12, (131, 258, 612, 285), 133, 261, "Validate raw files (rows, engines, regimes)", 22, G, 612, 1)
swap(12, (131, 677, 612, 704), 133, 680, "Evaluate on the test set, read once", 22, G, 612, 1)
swap(16, (1053, 402, 1362, 485), 1055, 405, "Created 78 test functions (124 test cases), run on the laptop.",
     23, G, 1362, 3)

# ---- slide 14: four findings, each with its numbers
p = d[13]
wipe(p, (812, 422, 1370, 712), NAVY)          # removes old text (dots are line art, kept, then redrawn below)
for dr in [x for x in p.get_drawings() if x["rect"].x0 > 800 and x["rect"].y0 > 400 and x["rect"].width < 15]:
    p.draw_rect(f.Rect(dr["rect"]) + (-1, -1, 1, 1), color=None, fill=NAVY)   # cover old dots
bullets = [
    "Full data (widened search), smallest student D vs teacher T, test RMSE: FD001 15.86 vs 14.52, "
    "FD002 14.01 vs 14.69, FD003 14.18 vs 14.01",
    "Full data: the teacher was never better than its best student by the pre-set margin, so distillation "
    "had nothing to add",
    "Gradient-boosted tree beat the time-attention Transformers (window 60: FD001 12.59 vs 14.20, FD002 "
    "11.83 vs 13.80); the sensor-attention student SD was best on FD001 (12.34)",
    "Main grid, window 30: an ensemble of five D students was the best time-attention model "
    "(FD001 14.82, FD002 13.77)",
]
y = 424
for b in bullets:
    p.draw_circle((821.1, y + 9.5), 3.36, color=None, fill=CORAL)
    r = f.Rect(834, y, 1362, y + 90)
    rc = text(p, r, b, 17.5, WHITE)
    used = 90 - rc
    y += used + 8
assert y < 712, y

# ---- slide 15: heading sentence and key insight
p = d[14]
wipe(p, (60, 164, 1380, 226), WHITE)
text(p, (65, 162, 1375, 250),
     "With only a fraction of the engines, students improved with distillation from a full-data teacher: "
     "attention distillation (KD_attn) helped in 7 / 11 / 8 of 12 cells and output distillation (KD_out) "
     "in 5 / 11 / 6, and neither hurt in any cell.", 21, GREY)
wipe(p, (96, 596, 690, 690), NAVY)
text(p, (101, 598, 690, 725),
     "The gain comes from the teacher's extra engines, not its size. The same large teacher trained on the "
     "student's few engines (T_f) helped in only 1 / 0 / 2 of 12 cells with KD_attn; a student-sized teacher "
     "trained on all engines (S_full) helped in 9 / 12 / 7.", 19, WHITE)

d.save(dst, garbage=3, deflate=True)
print("saved", dst)
