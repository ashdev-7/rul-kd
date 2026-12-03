"""Poster figures, generated only from the stored result files (no number typed by hand).

    python poster/make_poster_figures.py        (from the repository root)

Sources: results/costs.json (Fig 2), results/fewer_test_runs.csv (Figs 3-4, Table 1), results/fewer_test_summary.csv
(Fig 5). Every figure is drawn at the exact size (inches) it occupies on the poster, with one set of font sizes,
so chart text prints at the same size on every chart. Writes PNG (300 dpi) and the numbers used into poster/.
"""
import csv
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "poster")

# Size of each image on the poster canvas (inches); build_poster.js places it at exactly this size.
# The canvas is A3 x 2.5 (41.34 x 29.23 in), so everything prints at 0.4x on A3:
# chart text FS 21 -> 8.4 pt, labels FS-1 -> 8 pt, titles 23 -> 9.2 pt.
SIZES = {"fig2_cost.png": (16.6, 3.8), "fig5_full_data.png": (9.0, 5.4), "fig4_fractions.png": (7.35, 5.4),
         "fig6_helps.png": (10.0, 4.6), "fig3_controls_25pct.png": (8.0, 5.0)}
FS, FS_TITLE = 21, 23          # one font size for all chart text

# one colour per meaning, on every figure (validated with the dataviz palette checker)
TEACHER, STUDENT, ATTN, OUTK = "#f47230", "#257de0", "#00b894", "#f2a600"
SAME_ENGINES, SAME_SIZE, GRID, INK, INK2 = "#8c8c8c", "#6a4ce2", "#e6e6e6", "#191919", "#555555"
MODELS = ["T", "A", "B", "C", "D"]
STUDENTS = ["A", "B", "C", "D"]
SUBSETS = ["FD001", "FD002", "FD003"]
FRACS = ["0.1", "0.25", "0.5"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "axes.labelsize": FS, "legend.fontsize": FS, "axes.titlesize": FS_TITLE,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def new(name, ncols=1, **kw):
    return plt.subplots(1, ncols, figsize=SIZES[name], layout="constrained", **kw)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, facecolor="white")   # exact size: no tight crop
    plt.close(fig)


def value(ax, x, y, t, **kw):
    ax.text(x, y, t, ha="center", va="bottom", fontsize=FS, color=INK, fontweight="bold", **kw)


# ---------- data ----------
costs = json.load(open(os.path.join(RES, "costs.json")))["models"]
runs = defaultdict(list)
for r in csv.DictReader(open(os.path.join(RES, "fewer_test_runs.csv"))):
    runs[(r["dataset"], r["frac"], r["model"], r["arm"])].append(float(r["test_rmse"]))
cell = {k: st.mean(v) for k, v in runs.items()}
assert all(len(v) == 5 for v in runs.values()), "every cell has five seeds (6-10)"


def mean_cells(frac, arm):
    """Mean over the 12 cells (3 subsets x 4 students) of the five-seed means."""
    v = [cell[(d, frac, m, arm)] for d in SUBSETS for m in STUDENTS]
    assert len(v) == 12
    return st.mean(v)


numbers = {}
full_alone = st.mean(cell[(d, "1.0", m, "alone")] for d in SUBSETS for m in STUDENTS)

# ---------- Fig 2: cost ----------
fig, axes = new("fig2_cost.png", 3)
panels = [("Weights (log)", "params", True, lambda v: f"{v / 1e3:.1f}k" if v >= 1000 else f"{v:,.0f}"),
          ("FLOPs (log)", "flops", True, lambda v: f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:,.0f}k"),
          ("CPU time (ms)", "inference_ms", False, lambda v: f"{v:.2f}")]
for ax, (title, key, log, fmt) in zip(axes, panels):
    vals = [costs[m][key] for m in MODELS]
    bars = ax.bar(MODELS, vals, color=[TEACHER] + [STUDENT] * 4, width=0.6)
    for b, v in zip(bars, vals):
        value(ax, b.get_x() + b.get_width() / 2, v * 1.12 if log else v + 0.02, fmt(v))
    if log:
        ax.set_yscale("log")
        ax.set_ylim(min(vals) / 2, max(vals) * 8)
    else:
        ax.set_ylim(0, max(vals) * 1.3)
    ax.set_title(title)
    ax.set_xlim(-0.8, 4.6)
    style(ax)
numbers["fig2"] = {m: {k: costs[m][k] for k in ("params", "flops", "inference_ms", "size_mb")} for m in MODELS}
save(fig, "fig2_cost.png")

# ---------- controls at 25% (not on the poster; kept for the records) ----------
bars3 = [("Student\nalone", "alone", STUDENT), ("103k teacher,\nsame few\nengines", "kd_attn_T_f", SAME_ENGINES),
         ("Same-size\nteacher,\nall engines", "kd_attn_S_full", SAME_SIZE),
         ("103k teacher,\nall engines", "kd_attn_T_full", ATTN)]
vals = [mean_cells("0.25", arm) for _, arm, _ in bars3]
fig, ax = new("fig3_controls_25pct.png")
b = ax.bar([x for x, _, _ in bars3], vals, color=[c for _, _, c in bars3], width=0.62)
for bar, v in zip(b, vals):
    value(ax, bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.2f}")
ax.axhline(full_alone, color=INK2, ls="--", lw=1.2)
ax.set_ylim(0, 23)
ax.set_ylabel("Test RMSE (cycles)")
style(ax)
numbers["fig3"] = {arm: v for (_, arm, _), v in zip(bars3, vals)} | {"full_data_alone": full_alone}
save(fig, "fig3_controls_25pct.png")

# ---------- Fig 4 on the poster: alone vs attention distillation across fractions ----------
alone = [mean_cells(f, "alone") for f in FRACS] + [full_alone]
attn = [mean_cells(f, "kd_attn_T_full") for f in FRACS]
fig, ax = new("fig4_fractions.png")
pos = [0, 1, 2, 3]  # evenly spaced categories (not to scale), so labels have room
ax.plot(pos, alone, color=STUDENT, lw=2.5, marker="o", ms=9, label="Student alone")
ax.plot(pos[:3], attn, color=ATTN, lw=2.5, marker="o", ms=9, label="+ attention KD")
for x, a, d in zip(pos, alone, attn):
    ax.text(x + 0.1, a + 0.3, f"{a:.2f}", ha="left", va="bottom", fontsize=FS - 1, color=INK)
    ax.text(x - 0.1, d - 0.35, f"{d:.2f}\n(−{a - d:.2f})", ha="right", va="top", fontsize=FS - 1, color=INK)
ax.text(3.1, alone[3] + 0.3, f"{alone[3]:.2f}", ha="left", va="bottom", fontsize=FS - 1, color=INK)
ax.set_xticks(pos)
ax.set_xticklabels(["10%", "25%", "50%", "100%"])
ax.set_xlim(-1.0, 3.6)
ax.set_ylim(12, 28)
ax.set_xlabel("Engines given to the student")
ax.set_ylabel("Test RMSE (cycles)")
ax.legend(frameon=False, loc="upper right")
style(ax)
numbers["fig4"] = {"alone": dict(zip(["10%", "25%", "50%", "100%"], alone)),
                   "kd_attn_T_full": dict(zip(["10%", "25%", "50%"], attn))}
save(fig, "fig4_fractions.png")

# ---------- Fig 3 on the poster: full data, per subset ----------
fig, axes = new("fig5_full_data.png", 3, sharey=True)
numbers["fig5"] = {}
for ax, d in zip(axes, SUBSETS):
    keys = [(d, "1.0", "T", "T_full")] + [(d, "1.0", m, "alone") for m in STUDENTS]
    means = [st.mean(runs[k]) for k in keys]
    sds = [st.stdev(runs[k]) for k in keys]
    b = ax.bar(MODELS, means, yerr=sds, color=[TEACHER] + [STUDENT] * 4, width=0.7,
               error_kw={"ecolor": INK2, "capsize": 3, "lw": 1})
    for bar, m_ in zip(b, means):
        ax.text(bar.get_x() + bar.get_width() / 2, 1.0, f"{m_:.2f}", ha="center", va="bottom", rotation=90,
                fontsize=FS - 1, color="white", fontweight="bold")
    ax.set_title(d)
    ax.set_ylim(0, 23.5)
    style(ax)
    numbers["fig5"][d] = {m: {"mean": mu, "sd": s} for m, mu, s in zip(MODELS, means, sds)}
axes[0].set_ylabel("Test RMSE (cycles)")
save(fig, "fig5_full_data.png")

# ---------- Fig 5 on the poster: cells rated 'helps' ----------
summ = {(r["frac"], r["arm"]): r for r in csv.DictReader(open(os.path.join(RES, "fewer_test_summary.csv")))}
fig, ax = new("fig6_helps.png")
w = 0.36
numbers["fig6"] = {}
for i, f in enumerate(FRACS):
    for j, (arm, col) in enumerate([("kd_attn_T_full", ATTN), ("kd_out_T_full", OUTK)]):
        r = summ[(f, arm)]
        h = int(r["helps"])
        assert int(r["cells"]) == 12
        x = i + (j - 0.5) * w
        ax.bar(x, h, width=w - 0.03, color=col)
        value(ax, x, h + 0.2, str(h))
        numbers["fig6"][f"{f} {arm}"] = {"helps": h, "hurts": int(r["hurts"])}
ax.axhline(7, color=INK2, ls="--", lw=1.5)
ax.text(3.38, 7.15, "pre-set bar: 7", ha="right", va="bottom", fontsize=FS - 1, color=INK2)
ax.set_xlim(-0.6, 3.42)
ax.set_xticks(range(3))
ax.set_xticklabels(["10%", "25%", "50%"])
ax.set_xlabel("Engines given to the student")
ax.set_ylabel("Cells that help (of 12)")
ax.set_ylim(0, 14.8)
ax.set_yticks(range(0, 13, 2))
ax.legend(handles=[Patch(color=ATTN, label="Attention KD"), Patch(color=OUTK, label="Output KD")],
          frameon=False, loc="upper left", ncol=2)
style(ax)
save(fig, "fig6_helps.png")

# ---------- Table 1: 25% per subset ----------
numbers["table_25pct"] = {d: {"alone": st.mean(cell[(d, "0.25", m, "alone")] for m in STUDENTS),
                              "kd_attn_T_full": st.mean(cell[(d, "0.25", m, "kd_attn_T_full")] for m in STUDENTS)}
                          for d in SUBSETS}

with open(os.path.join(OUT, "poster_numbers.json"), "w") as f:
    json.dump(numbers, f, indent=1)
print("figures written:", ", ".join(SIZES))
