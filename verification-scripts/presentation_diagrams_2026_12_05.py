"""Slide-sized redraws of the presentation's three diagrams (same content as the originals; checked against the code).

    python verification-scripts/presentation_diagrams_2026_12_05.py <out_dir>

Fig 1 data pipeline (code/rulkd/data.py), Fig 2 study architecture, Fig 3 encoder (code/rulkd/model.py SIZES).
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from rulkd import data, model  # noqa: E402

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

# facts the diagrams state, taken from the code
assert len(data.SENSORS) == 14 and data.T_MIN == 20 and data.CAP == 125
assert model.SIZES == {"T": (64, 3, 4), "A": (32, 2, 4), "B": (16, 2, 2), "C": (16, 1, 2), "D": (8, 1, 2)}
import json  # noqa: E402

_c = json.load(open(os.path.join(ROOT, "results", "costs.json")))["models"]
assert [_c[m]["params"] for m in "TABCD"] == [103489, 18625, 5217, 2993, 985]

plt.rcParams.update({"font.family": "Calibri", "font.size": 18, "text.color": "#111111"})
STY = {"grey": ("#ececec", "#666666"), "blue": ("#dce8f5", "#2f6db5"), "orange": ("#fce5d0", "#d9822b"),
       "purple": ("#e8dff5", "#6a4ca0"), "yellow": ("#fff3c4", "#b8971e"), "green": ("#e0efe3", "#3d8a4f")}
RED, ARROW, GREYLINE = "#b33a3a", "#333333", "#9a9a9a"


def box(ax, x, y, w, h, text, sty, size=20):
    fc, ec = STY[sty]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15", fc=fc, ec=ec, lw=2.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold", linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, color=ARROW, dashed=False, rad=0.0, lw=2.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=22, color=color, lw=lw,
                                 linestyle=(0, (5, 3)) if dashed else "-", connectionstyle="arc3,rad=%s" % rad,
                                 shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=220, facecolor="white")
    plt.close(fig)


# ---------- Fig 1: data preparation pipeline ----------
fig, ax = canvas(16, 4.3)
labels = [("Raw C-MAPSS\ntrain_FDxxx.txt\n(26 columns)", "grey"),
          ("Engine split\n80 % train /\n20 % validation\n(seeded by engine)", "blue"),
          ("Per-regime z-score\n(fit on training\nengines only,\n14 sensors)", "blue"),
          ("Sliding windows\nlength 30, t >= 20\nleft-padded;\nRUL = min(n-t, 125)", "orange"),
          ("Optional engine\nfraction 10/25/50 %\n(seeded subset of\ntraining engines)", "purple")]
w, gap, x = 2.7, 0.47, 0.3
for i, (t, s) in enumerate(labels):
    box(ax, x, 1.15, w, 2.85, t, s, size=21)
    if i < len(labels) - 1:
        arrow(ax, (x + w + 0.04, 2.575), (x + w + gap - 0.04, 2.575))
    x += w + gap
ax.text(8, 0.5, "Test side: last 30-cycle window of each test engine, scaled with the statistics of the same seed's "
        "training split; label = min(RUL, 125)", ha="center", va="center", fontsize=17, style="italic", color="#444444")
save(fig, "fig1_pipeline.png")

# ---------- Fig 2: architecture of the study ----------
fig, ax = canvas(16, 9.2)
H = 1.35
cm = box(ax, 0.3, 7.5, 3.6, H, "NASA C-MAPSS\nFD001 / FD002 / FD003\n(train, test, RUL files)", "grey")
dm = box(ax, 5.6, 7.5, 4.6, H, "Data module (data.py)\nper-regime z-score, windows,\nRUL cap 125, engine splits", "blue")
wt = box(ax, 12.0, 7.5, 3.7, H, "Windowed tensors\n(per seed, per fraction)", "grey")
arrow(ax, (3.9, 8.17), (5.6, 8.17))
arrow(ax, (10.2, 8.17), (12.0, 8.17))
te = box(ax, 0.3, 4.75, 3.3, 1.6, "Teacher T\n103,489 weights\ntrained on all engines", "orange")
st = box(ax, 4.3, 4.75, 3.9, 1.6, "Students A, B, C, D\n18,625 / 5,217 / 2,993 / 985\ntrained alone", "orange")
da = box(ax, 8.9, 4.75, 3.9, 1.6, "Distillation arms\nkd_out: output MSE\nkd_attn: output + attention KL", "purple")
co = box(ax, 13.4, 4.75, 2.3, 1.6, "Controls\nT_f, S_full, self,\nensembles, GBT,\nMLP, LSTM", "yellow", size=17.5)
src = (13.85, 7.5)
for b in (te, st, da, co):
    arrow(ax, src, (b[0] + b[2] / 2, 6.35), color=GREYLINE, lw=1.8)
arrow(ax, (3.6, 5.55), (4.3, 5.55), color=RED, dashed=True)
arrow(ax, (1.95, 4.75), (10.85, 4.75), color=RED, dashed=True, rad=0.2)
ax.text(6.4, 3.62, "frozen teacher outputs + attention", ha="center", fontsize=16, style="italic", color=RED)
tu = box(ax, 0.3, 1.95, 4.6, H, "Tuning on validation engines (seed 0)\nlr, dropout, weight decay, alpha, beta\n"
         "frozen to configs_frozen*.json + SHA-256", "green", size=17.5)
fr = box(ax, 5.8, 1.95, 4.2, H, "Final runs: ten (or five) seeds\none .json + .pt per run\n(run name = hash of settings)",
         "green", size=18)
ev = box(ax, 10.9, 1.95, 4.8, H, "Evaluation (test read once)\nlast window of each test engine\nRMSE, NASA score", "blue",
         size=18)
arrow(ax, (6.25, 4.75), (2.6, 3.3), color=GREYLINE, lw=1.8)
arrow(ax, (4.9, 2.62), (5.8, 2.62))
arrow(ax, (10.0, 2.62), (10.9, 2.62))
rp = box(ax, 2.3, 0.2, 5.4, 1.15, "Reports (report*.py): paired differences,\nbootstrap CIs, verdict rule, figures", "grey",
         size=18)
cs = box(ax, 8.6, 0.2, 5.6, 1.15, "Cost module (costs.py): parameters,\nfile size, FLOPs, 1-thread CPU latency", "grey",
         size=18)
arrow(ax, (7.9, 1.95), (5.0, 1.35), color=GREYLINE, lw=1.8)
arrow(ax, (13.3, 1.95), (11.4, 1.35), color=GREYLINE, lw=1.8)
save(fig, "fig2_architecture.png")

# ---------- Fig 3: encoder (left to right) ----------
fig, ax = canvas(16, 4.9)
steps = [("Input window\n30 cycles x\n14 sensors", "grey"), ("Linear\nprojection\n14 -> d", "blue"),
         ("+ learned\npositional\nembedding\n(30 x d)", "blue"),
         ("Encoder block x L\nLayerNorm > multi-head\nself-attention (h heads)\n> residual\nLayerNorm > Linear d->2d\n"
          "> GELU > Linear 2d->d\n> residual", "orange"),
         ("Final\nLayerNorm +\nmean over the\n30 time steps", "blue"), ("Linear d -> 1\n(scaled RUL,\nx125 = cycles)", "green")]
widths = [2.0, 1.9, 1.9, 3.55, 2.15, 2.0]
x = 0.3
for i, ((t, s), w) in enumerate(zip(steps, widths)):
    box(ax, x, 1.6, w, 3.1, t, s, size=18.5)
    if i < len(steps) - 1:
        arrow(ax, (x + w + 0.03, 3.15), (x + w + 0.37, 3.15))
    x += w + 0.4
ax.text(8, 1.05, "Sizes (d, L, h):  T = (64, 3, 4)   A = (32, 2, 4)   B = (16, 2, 2)   C = (16, 1, 2)   D = (8, 1, 2)",
        ha="center", fontsize=18, fontweight="bold")
ax.text(8, 0.35, "Weights:  T 103,489   A 18,625   B 5,217   C 2,993   D 985   (T is 5.6x to 105x larger than the students)",
        ha="center", fontsize=17)
save(fig, "fig3_encoder.png")
print("written to", OUT)

# ---------- Fig 3, vertical (for the right-hand panel of the algorithms slide) ----------
fig, ax = canvas(8, 8.6)
vsteps = [("Input window  (30 cycles x 14 sensors)", "grey", 0.75), ("Linear projection  14 -> d", "blue", 0.75),
          ("+ learned positional embedding (30 x d)", "blue", 0.75),
          ("Encoder block x L\nLayerNorm > multi-head self-attention (h heads) > residual\n"
           "LayerNorm > Linear d->2d > GELU > Linear 2d->d > residual", "orange", 1.45),
          ("Final LayerNorm  +  mean over the 30 time steps", "blue", 0.75),
          ("Linear d -> 1   (scaled RUL, x125 = cycles)", "green", 0.75)]
y = 8.35
for i, (t, s, h) in enumerate(vsteps):
    box(ax, 0.25, y - h, 7.5, h, t, s, size=15.5)
    if i < len(vsteps) - 1:
        arrow(ax, (4.0, y - h - 0.02), (4.0, y - h - 0.36))
    y -= h + 0.38
ax.text(4, 0.75, "Sizes (d, L, h):  T (64, 3, 4)  A (32, 2, 4)  B (16, 2, 2)  C (16, 1, 2)  D (8, 1, 2)", ha="center",
        fontsize=14.5, fontweight="bold")
ax.text(4, 0.25, "Weights:  T 103,489  A 18,625  B 5,217  C 2,993  D 985", ha="center", fontsize=14.5)
save(fig, "fig3_encoder_vertical.png")
print("vertical encoder written")
