"""Stage 2 of the final-presentation fixes: large graphs on their own slides, slide references, no FD004.

    python verification-scripts/fix_final_presentation_2026_12_05.py Final_Presentation.pptx.pdf <tmp.pdf>
    python verification-scripts/presentation_charts_2026_12_05.py <charts_dir>
    python verification-scripts/layout_final_presentation_2026_12_05.py <tmp.pdf> <charts_dir> <out.pdf>

Reference texts are copied from the end-semester report (CPG256_End_Sem_Report_TIET_Format_Updated.pdf);
the slides number them in order of first citation in the deck, independently of the report.
"""
import os
import sys

import pymupdf as f

src_path, charts, out_path = sys.argv[1:4]
src = f.open(src_path)
CAL, CALB, CAMB = "C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/cambriab.ttf"
FONTS = {"cal": f.Font(fontfile=CAL), "calb": f.Font(fontfile=CALB), "camb": f.Font(fontfile=CAMB)}
FILES = {"cal": CAL, "calb": CALB, "camb": CAMB}
rgb = lambda h: tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # noqa: E731
NAVY, TITLE, GREY, CAPT, PALE, CORAL, WHITE = (rgb("1d2661"), rgb("1e2761"), rgb("44475a"), rgb("9098b0"),
                                               rgb("cadcfc"), rgb("f96167"), (1, 1, 1))
W = 1440


def fill_of(page, rect):
    from collections import Counter
    pm = page.get_pixmap(dpi=72, clip=f.Rect(rect))
    c = Counter(pm.pixel(x, y) for x in range(0, pm.width, 2) for y in range(0, pm.height, 2)).most_common(1)[0][0]
    return tuple(v / 255 for v in c)


def wipe(page, rect, fill=None):
    page.add_redact_annot(f.Rect(rect), fill=fill if fill is not None else fill_of(page, rect))
    page.apply_redactions(images=f.PDF_REDACT_IMAGE_NONE, graphics=f.PDF_REDACT_LINE_ART_NONE)


def put(page, xy, s, font, size, color, spacing=0.0):
    page.insert_font(fontname=font, fontfile=FILES[font])
    if not spacing:
        page.insert_text(xy, s, fontname=font, fontsize=size, color=color)
        return
    x, y = xy
    for ch in s:
        page.insert_text((x, y), ch, fontname=font, fontsize=size, color=color)
        x += FONTS[font].text_length(ch, fontsize=size) + spacing


def wrap(s, font, size, width):
    lines, cur = [], ""
    for w in s.split(" "):
        t = (cur + " " + w).strip()
        if FONTS[font].text_length(t, fontsize=size) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def para(page, x, y, s, font, size, color, width, pitch=1.2, indent=0.0):
    for i, ln in enumerate(wrap(s, font, size, width - indent)):
        put(page, (x + (indent if i else 0), y + i * pitch * size), ln, font, size, color)
    return y + len(wrap(s, font, size, width - indent)) * pitch * size


def retext(page, old, new, font=None):
    """Replace one text span (found by its exact text) in place: same origin, size and colour."""
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                if s["text"].strip() == old:
                    wipe(page, f.Rect(s["bbox"]) + (-1, -1, 1, 1))
                    fnt = font or ("calb" if "Bold" in s["font"] else "cal")
                    c = s["color"]
                    put(page, s["origin"], new, fnt, s["size"], ((c >> 16 & 255) / 255, (c >> 8 & 255) / 255, (c & 255) / 255))
                    return
    raise KeyError((page.number + 1, old))


# ---------------- edits on existing slides (numbers are the original slide numbers) ----------------
S = lambda n: src[n - 1]  # noqa: E731
retext(S(5), "Objective 4 evaluated on FD001 to FD003; FD004 not run", "Objective 4 evaluated on FD001, FD002 and FD003")
for old, new in (("DAST [13]", "DAST [1]"), ("TBiGNet [14]", "TBiGNet [2]"), ("KDnet-RUL [7]", "KDnet-RUL [3]"),
                 ("A-DDF [17]", "A-DDF [4]"), ("TransKD [27]", "TransKD [5]")):
    retext(S(6), old, new)

# slide 14: KPI tiles stay; the graph moves to its own slide; findings span the full width in a 2 x 2 grid
p = S(14)
wipe(p, (55, 362, 1390, 745), WHITE)
p.draw_rect(f.Rect(65, 375, 1375, 727), color=None, fill=NAVY, radius=0.035)
put(p, (94, 408), "OTHER IMPORTANT FINDINGS", "calb", 18, PALE, spacing=2.6)
FIND = [
    "Full data (widened search), smallest student D vs teacher T, test RMSE: FD001 15.86 vs 14.52, FD002 14.01 vs "
    "14.69, FD003 14.18 vs 14.01",
    "Full data: the teacher was never better than its best student by the pre-set margin, so distillation had "
    "nothing to add",
    "Gradient-boosted tree beat the time-attention Transformers (window 60: FD001 12.59 vs 14.20, FD002 11.83 vs "
    "13.80); the sensor-attention student SD was best on FD001 (12.34)",
    "Main grid, window 30: an ensemble of five D students was the best time-attention model (FD001 14.82, FD002 "
    "13.77)",
]
for i, t in enumerate(FIND):
    x, y = (100 if i % 2 == 0 else 735), (485 if i < 2 else 625)
    p.draw_circle((x + 3, y - 6), 3.4, color=None, fill=CORAL)
    para(p, x + 16, y, t, "cal", 19.5, WHITE, 590)


# ---------------- new slides ----------------
def new_slide(doc, title, header=None):
    doc.insert_pdf(src, from_page=10, to_page=10)       # slide 11 as template (header, title position, footer)
    pg = doc[-1]
    wipe(pg, (55, 72, 1390, 800), WHITE)                # title and body
    put(pg, (64.8, 123.2), title, "camb", 45, TITLE)
    if header:
        wipe(pg, (55, 38, 600, 68), WHITE)
        put(pg, (64.8, 59.2), header, "calb", 20, CORAL, spacing=2.9)
    return pg


def chart_slide(doc, title, png, caption, note=None, header=None, max_w=1240, max_h=455):
    pg = new_slide(doc, title, header)
    pix = f.Pixmap(png)
    w = min(max_w, max_h * pix.width / pix.height)
    h = w * pix.height / pix.width
    top0 = 160 if note else 160 + (560 - h) / 2 * 0.6
    r = f.Rect((W - w) / 2, top0, (W + w) / 2, top0 + h)
    pg.insert_image(r, filename=png)
    cw = FONTS["cal"].text_length(caption, fontsize=17)
    put(pg, ((W - cw) / 2, r.y1 + 22), caption, "cal", 17, CAPT)
    assert r.y1 + 22 < 770, (title, r)
    if not note:
        return pg
    top = r.y1 + 42
    lines = wrap(note, "cal", 21, 1230)
    box = f.Rect(65, top, 1375, top + 30 + len(lines) * 26)
    assert box.y1 < 770, (title, box)
    pg.draw_rect(box, color=None, fill=NAVY, radius=0.12)
    para(pg, 105, top + 30, note, "cal", 21, WHITE, 1230, pitch=1.24)
    return pg


MONO = "C:/Windows/Fonts/consola.ttf"
FONTS["mono"], FILES["mono"] = f.Font(fontfile=MONO), MONO
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def console_slide(doc, title, bar, command, lines, caption):
    """A terminal window drawn as real text: the lines are read from the result file, unchanged."""
    pg = new_slide(doc, title)
    x0, x1, y0, y1 = 65, 1375, 160, 735
    body = ["$ " + command] + lines
    longest = max(FONTS["mono"].text_length(s, fontsize=1) for s in body)
    size = min(20.0, (x1 - x0 - 50) / longest, (y1 - y0 - 70) / (len(body) * 1.32))
    y1 = min(y1, y0 + 34 + 18 + size + (len(body) - 1) * 1.32 * size + 28)
    pg.draw_rect(f.Rect(x0, y0, x1, y1), color=None, fill=rgb("1e1f24"), radius=0.025)
    pg.draw_rect(f.Rect(x0, y0, x1, y0 + 34), color=None, fill=rgb("3a3d46"), radius=0.4)
    pg.draw_rect(f.Rect(x0, y0 + 20, x1, y0 + 34), color=None, fill=rgb("3a3d46"))
    for i, c in enumerate(("ff5f56", "ffbd2e", "27c93f")):
        pg.draw_circle((x0 + 22 + i * 20, y0 + 17), 6, color=None, fill=rgb(c))
    bw = FONTS["cal"].text_length(bar, fontsize=15)
    put(pg, ((x0 + x1 - bw) / 2, y0 + 22), bar, "cal", 15, rgb("d6d8de"))
    y = y0 + 34 + 18 + size
    for i, s in enumerate(body):
        put(pg, (x0 + 25, y), s, "mono", size, rgb("8fd3ff") if i == 0 else rgb("e8e8e8"))
        y += 1.32 * size
    cw = FONTS["cal"].text_length(caption, fontsize=17)
    put(pg, ((W - cw) / 2, y1 + 24), caption, "cal", 17, CAPT)
    return size


def file_lines(name, first, last):
    """Lines first..last (1-based, inclusive) of a result file, trailing spaces removed."""
    ls = open(os.path.join(RES, name), encoding="utf-8").read().splitlines()
    return [s.rstrip() for s in ls[first - 1:last]]


C = lambda n: os.path.join(charts, n)  # noqa: E731


def swap_image(page, rect, png):
    """Replace the low-resolution figure inside rect with a redrawn one, centred, same box."""
    wipe(page, f.Rect(rect), WHITE)
    page.insert_image(f.Rect(rect), filename=png, keep_proportion=True)


# Table of contents (slide 2): the twelve sections of the guideline order, in the slide's own card style
TOC = ["Background of the Project", "Scope and Utility", "Objectives", "Literature Survey",
       "Architecture of the Project", "Techniques and Tools Used", "Most Relevant Snapshots",
       "Methodology and Algorithms", "Results and Performance Analysis", "Key Highlights and Deliverables",
       "Professional and Technical Learning", "Individual Roles and Learning Outcomes"]
p2 = S(2)
wipe(p2, (55, 168, 1390, 760), WHITE)
CARD, GREEN = (0.8941, 0.9098, 0.949), (0.1725, 0.6078, 0.4196)
for k, t in enumerate(TOC):
    col, row = k % 2, k // 2
    x, y = (65 if col == 0 else 732), 172 + row * 96
    p2.draw_rect(f.Rect(x, y, x + 643, y + 80), color=None, fill=CARD, radius=0.14)
    p2.draw_circle((x + 50, y + 40), 27, color=None, fill=GREEN)
    n = str(k + 1)
    put(p2, (x + 50 - FONTS["calb"].text_length(n, fontsize=23) / 2, y + 48), n, "calb", 23, WHITE)
    put(p2, (x + 105, y + 49), t, "cal", 26, TITLE)

# methodology (12) and algorithms (13): crisp redraws in the same panels
swap_image(S(12), (652, 184, 1365, 426), C("fig1_pipeline.png"))
swap_image(S(13), (922, 187, 1361, 607), C("fig3_encoder_vertical.png"))

# learning-outcomes slide: "Thank You" moves to the last slide (text removed, background kept)
p19 = S(19)
for b in p19.get_text("dict")["blocks"]:
    for ln in b.get("lines", []):
        for sp in ln["spans"]:
            if sp["text"].strip() == "Thank You":
                p19.add_redact_annot(f.Rect(sp["bbox"]), fill=False)
p19.apply_redactions(images=f.PDF_REDACT_IMAGE_NONE, graphics=f.PDF_REDACT_LINE_ART_NONE)

def retitle(page, new):
    wipe(page, (55, 72, 1390, 142), WHITE)
    put(page, (64.8, 123.2), new, "camb", 45, TITLE)


retitle(S(5), "Objectives")                                   # guideline item 5 wording

# slide 17 = "Individual roles and learning outcomes" on one slide: role cards stay; the bottom box (which
# described one member only) now lists the student learning outcomes from the old slide 19
p17 = S(18)
retitle(p17, "Individual Roles and Learning Outcomes")
wipe(p17, (66, 588, 1374, 726), CARD)
put(p17, (100, 617), "LEARNING OUTCOMES", "calb", 18, CORAL, spacing=2.6)
SO = [("SO 1.1", "Problem identification and formulation"),
      ("SO 1.2", "Application of mathematics, statistics and engineering concepts"),
      ("SO 2.1", "Design and development of computing systems"),
      ("SO 2.2", "Analysis of computational cost and performance"),
      ("SO 3.1", "Technical documentation"), ("SO 3.3", "Communication and teamwork"),
      ("SO 4.1", "Ethical and professional responsibilities")]
for k, (code, txt) in enumerate(SO):
    x, y = (100 if k < 4 else 760), 643 + (k % 4) * 22
    put(p17, (x, y), code, "calb", 17, CORAL)
    put(p17, (x + 62, y), txt, "cal", 17, TITLE)

# ---------------- assembly in the guideline order (19 slides) ----------------
out = f.open()
out.insert_pdf(src, from_page=0, to_page=6)                     # 1 title, 2 contents, 3 background, 4 scope and utility,
                                                                # 5 objectives, 6-7 literature survey
chart_slide(out, "Architecture of the Project (Block Diagram)", C("fig2_architecture.png"),        # 8
            "Figure 2: Block diagram of the teacher-student distillation study", header="DETAILED DESIGN", max_h=560)
out.insert_pdf(src, from_page=8, to_page=8)                     # 9 techniques and tools used
fewer = file_lines("fewer_test_report.txt", 1, 22)              # 10 most relevant snapshot: the final test run
assert fewer[0].startswith("Section 25.6") and fewer[-1].startswith(" 0.50 kd_attn_S_full"), fewer[-1]
console_slide(out, "Most Relevant Snapshots of the Project", "rulkd.fewer_test - section 25.6 summary "
              "(results/fewer_test_report.txt)", "python -m rulkd.fewer_test --out ../results "
              "--confirm-validation-recorded", fewer,
              "Snapshot: final fewer-engine test run; cells (of 12) where each distillation arm helps or hurts")
out.insert_pdf(src, from_page=11, to_page=17)                   # 11 methodology, 12 algorithms, 13 results,
                                                                # 14 limited data, 15 key highlights and deliverables,
                                                                # 16 professional and technical learning,
                                                                # 17 individual roles and learning outcomes

REFS_ALL = [
    'A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure '
    'simulation," in Proc. Int. Conf. Prognostics and Health Management (PHM), Denver, CO, USA, 2008, pp. 1-9.',
    'Z. Zhang, W. Song, and Q. Li, "Dual aspect self-attention based on transformer for remaining useful life '
    'prediction," IEEE Trans. Instrumentation and Measurement, 2022; arXiv:2106.15842, 2021.',
    'L. Wang, Y. Li, H. Liu, and T. Liu, "A lightweight transformer edge intelligence model for RUL prediction '
    'classification," Sensors, vol. 25, no. 13, p. 4224, 2025.',
    'Q. Xu et al., "KDnet-RUL: A knowledge distillation framework to compress deep neural networks for machine '
    'remaining useful life prediction," IEEE Trans. Industrial Electronics, 2021, doi: 10.1109/TIE.2021.3057030.',
    'X. Cheng, J. K. Chaw, S. Sahrani, M. C. Ang, S. S. Gunasekaran, M. A. Mahmoud, H. B. Zaman, Y. Zhao, and F. Ren, '
    '"An adaptive dual distillation framework for efficient remaining useful life prediction," Complex & Intelligent '
    'Systems, vol. 11, 2025, Art. no. 253.',
    'R. Liu, K. Yang, A. Roitberg, J. Zhang, K. Peng, H. Liu, Y. Wang, and R. Stiefelhagen, "TransKD: Transformer '
    'knowledge distillation for efficient semantic segmentation," IEEE Trans. Intelligent Transportation Systems, 2024.',
    'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in Proc. Advances in '
    'Neural Information Processing Systems (NeurIPS), 2019, pp. 8024-8035.',
    'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," J. Machine Learning Research, vol. 12, '
    'pp. 2825-2830, 2011.',
    'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in Proc. Int. Conf. Learning '
    'Representations (ICLR), 2019.',
    'A. Vaswani et al., "Attention is all you need," in Proc. Advances in Neural Information Processing Systems '
    '(NeurIPS), 2017, pp. 5998-6008.',
    'G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015.',
    '"rul-kd: Optimized transformer-based RUL prediction via knowledge distillation (code, protocol, decision log, '
    'results)," GitHub repository. [Online]. Available: https://github.com/ashdev-7/rul-kd [Accessed: Nov. 23, 2026].',
]
# the slides cite only the five literature-survey papers (slide 6), numbered in the order they appear there
REFS = [REFS_ALL[k] for k in (1, 2, 3, 4, 5)]           # DAST, TBiGNet, KDnet-RUL, A-DDF, TransKD
assert [r.split('"')[1].split(":")[0][:12] for r in REFS][0].startswith("Dual aspect")
REFS = [r.replace("pp. 1-9", "pp. 1\u20139").replace("8024-8035", "8024\u20138035").replace("2825-2830", "2825\u20132830")
        .replace("5998-6008", "5998\u20136008") for r in REFS]
pg = new_slide(out, "References", header="REFERENCES")
y = 200
for i, r in enumerate(REFS, 1):
    put(pg, (65, y), "[%d]" % i, "calb", 21, TITLE)
    y = para(pg, 113, y, r, "cal", 21, GREY, 1262, pitch=1.25) + 24
assert y < 715, y
put(pg, (65, 760), "Thank You", "camb", 30, TITLE)
n_pages = len(out)
assert n_pages == 18, n_pages

# slide 6 footnote now points to the references slide
retext(out[5], "Reference numbers follow the project report.",
       "Full references on slide %d." % n_pages)

# footer page numbers: renumber every slide after the title slide
for i in range(1, n_pages):
    pg = out[i]
    wipe(pg, (1350, 770, 1400, 795), fill_of(pg, (1300, 770, 1349, 795)))
    s = str(i + 1)
    put(pg, (1386 - FONTS["cal"].text_length(s, fontsize=14), 787), s, "cal", 14, CAPT)

out.save(out_path, garbage=3, deflate=True)
print("pages:", n_pages, "->", out_path)
