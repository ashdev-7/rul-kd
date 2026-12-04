"""Charts for the video, in one restrained palette, computed from results/ and cross-checked against the poster.

    set RULKD_DATA=<C-MAPSS folder>      (for the sensor plot)
    python video/make_video_figures.py

Every plotted value is recomputed here from results/ and asserted equal to poster/poster_numbers.json (written by
poster/make_poster_figures.py), so the video and the poster cannot disagree.
Palette: navy = teacher / distillation; light blue = students / output KD; grey = student alone.
"""
import csv
import json
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES, OUT = os.path.join(ROOT, "results"), os.path.join(HERE, "build", "charts")
os.makedirs(OUT, exist_ok=True)

NAVY, LIGHT, GREY, INK, MUTED, GRID = "#0B2A6F", "#8FB0E6", "#A3A9B5", "#1F2937", "#6B7280", "#E5E7EB"
for f in ("segoeui.ttf", "seguisb.ttf"):
    font_manager.fontManager.addfont(os.path.join(r"C:\Windows\Fonts", f))
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 17, "axes.edgecolor": "#9CA3AF",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 19,
                     "axes.titleweight": "semibold", "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
DPI = 120                                         # figure inches x 120 = pixels on the 1920 x 1080 slide

poster = json.load(open(os.path.join(ROOT, "poster", "poster_numbers.json")))
costs = json.load(open(os.path.join(RES, "costs.json")))["models"]
runs = defaultdict(list)
for r in csv.DictReader(open(os.path.join(RES, "fewer_test_runs.csv"))):
    runs[(r["dataset"], r["frac"], r["model"], r["arm"])].append(float(r["test_rmse"]))
assert all(len(v) == 5 for v in runs.values())
cell = {k: st.mean(v) for k, v in runs.items()}
S, STU, MODELS, FR = ["FD001", "FD002", "FD003"], ["A", "B", "C", "D"], ["T", "A", "B", "C", "D"], ["0.1", "0.25", "0.5"]
mean12 = lambda f, arm: st.mean(cell[(d, f, m, arm)] for d in S for m in STU)


def same(a, b):
    assert abs(a - b) < 1e-9, (a, b)


def grid(ax):
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, facecolor="white")
    plt.close(fig)


# ---- cost ----
fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), layout="constrained")
for ax, (title, key, log, fmt) in zip(axes, [
        ("Weights (log scale)", "params", True, lambda v: f"{v:,.0f}"),
        ("FLOPs per window (log scale)", "flops", True, lambda v: f"{v / 1e6:.2f} M" if v >= 1e6 else f"{v / 1e3:.0f} k"),
        ("CPU time per window (ms)", "inference_ms", False, lambda v: f"{v:.2f}")]):
    vals = [costs[m][key] for m in MODELS]
    for m, v in zip(MODELS, vals):
        same(v, poster["fig2"][m][key])
    b = ax.bar(MODELS, vals, color=[NAVY] + [LIGHT] * 4, width=0.62)
    for bar, v in zip(b, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v * (1.15 if log else 1) + (0 if log else 0.025), fmt(v),
                ha="center", va="bottom", fontsize=15, color=INK)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(min(vals) / 2, max(vals) * 8)
    else:
        ax.set_ylim(0, 1.3)
    ax.set_title(title)
    grid(ax)
save(fig, "cost.png")

# ---- full data ----
fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2), sharey=True, layout="constrained")
for ax, d in zip(axes, S):
    keys = [(d, "1.0", "T", "T_full")] + [(d, "1.0", m, "alone") for m in STU]
    mu, sd = [st.mean(runs[k]) for k in keys], [st.stdev(runs[k]) for k in keys]
    for m, a, s_ in zip(MODELS, mu, sd):
        same(a, poster["fig5"][d][m]["mean"]); same(s_, poster["fig5"][d][m]["sd"])
    b = ax.bar(MODELS, mu, yerr=sd, color=[NAVY] + [LIGHT] * 4, width=0.66,
               error_kw={"ecolor": MUTED, "capsize": 4, "lw": 1.2})
    for bar, a, s_ in zip(b, mu, sd):
        ax.text(bar.get_x() + bar.get_width() / 2, 1.0, f"{a:.2f}", ha="center", va="bottom", rotation=90,
                fontsize=15, color="white" if bar.get_facecolor()[0] < 0.3 else INK)
    ax.set_title(d)
    ax.set_ylim(0, 24)
    grid(ax)
axes[0].set_ylabel("Test RMSE (cycles), mean ± sd over 5 seeds")
fig.legend(handles=[Patch(color=NAVY, label="Teacher T (103,489 weights)"),
                    Patch(color=LIGHT, label="Students A–D trained alone (18,625 → 985)")],
           loc="outside lower center", ncol=2, fontsize=16)
save(fig, "full_data.png")

# ---- fewer engines: alone vs attention KD ----
full_alone = st.mean(cell[(d, "1.0", m, "alone")] for d in S for m in STU)
alone = [mean12(f, "alone") for f in FR] + [full_alone]
attn = [mean12(f, "kd_attn_T_full") for f in FR]
for k, a in zip(["10%", "25%", "50%", "100%"], alone):
    same(a, poster["fig4"]["alone"][k])
for k, a in zip(["10%", "25%", "50%"], attn):
    same(a, poster["fig4"]["kd_attn_T_full"][k])
fig, ax = plt.subplots(figsize=(7.6, 6.0), layout="constrained")
pos = [0, 1, 2, 3]
ax.plot(pos, alone, color=GREY, lw=3, marker="o", ms=10, label="Student alone")
ax.plot(pos[:3], attn, color=NAVY, lw=3, marker="o", ms=10, label="Student + attention KD (fleet teacher)")
for x, a, d_ in zip(pos, alone, attn):
    ax.text(x + 0.1, a + 0.25, f"{a:.2f}", ha="left", va="bottom", fontsize=15, color=MUTED)
    ax.text(x - 0.1, d_ - 0.3, f"{d_:.2f}", ha="right", va="top", fontsize=15, color=NAVY, fontweight="semibold")
ax.text(3.1, alone[3] + 0.25, f"{alone[3]:.2f}", ha="left", va="bottom", fontsize=15, color=MUTED)
ax.set_xticks(pos, ["10%", "25%", "50%", "100%"])
ax.set_xlim(-0.8, 3.6)
ax.set_ylim(13, 26)
ax.set_xlabel("Training engines given to the student")
ax.set_ylabel("Test RMSE (cycles), mean of 12 cells")
ax.legend(loc="upper right", fontsize=15)
grid(ax)
save(fig, "fractions.png")

# ---- cells rated helps ----
summ = {(r["frac"], r["arm"]): r for r in csv.DictReader(open(os.path.join(RES, "fewer_test_summary.csv")))}
fig, ax = plt.subplots(figsize=(7.6, 6.0), layout="constrained")
w = 0.36
for i, f in enumerate(FR):
    for j, (arm, col) in enumerate([("kd_attn_T_full", NAVY), ("kd_out_T_full", LIGHT)]):
        h = int(summ[(f, arm)]["helps"])
        assert h == poster["fig6"][f"{f} {arm}"]["helps"] and int(summ[(f, arm)]["hurts"]) == 0
        x = i + (j - 0.5) * w
        ax.bar(x, h, width=w - 0.04, color=col)
        ax.text(x, h + 0.15, str(h), ha="center", va="bottom", fontsize=17, color=INK, fontweight="semibold")
ax.axhline(7, color=MUTED, ls="--", lw=1.5)
ax.text(3.3, 7.2, "pre-set bar:" + chr(10) + "7 of 12", ha="right", va="bottom", fontsize=14, color=MUTED)
ax.set_xticks(range(3), ["10%", "25%", "50%"])
ax.set_xlim(-0.55, 3.35)
ax.set_ylim(0, 13.5)
ax.set_yticks(range(0, 13, 2))
ax.set_xlabel("Training engines given to the student")
ax.set_ylabel("Cells (of 12) rated “helps”")
ax.legend(handles=[Patch(color=NAVY, label="Attention KD"), Patch(color=LIGHT, label="Output KD")],
          loc="upper left", ncol=2, fontsize=15)
grid(ax)
save(fig, "helps.png")

# ---- problem slide: one real training engine ----
sys.path.insert(0, os.path.join(ROOT, "code"))
from rulkd import data  # noqa: E402
df = data.load_train(data.default_data_dir(), "FD001")
tr, _ = data.split_engines(df.unit.to_numpy(), 6)                     # the model's own scaling (seed 6):
xs = data.apply_scaler(df, data.fit_scaler(df[df.unit.isin(tr)]))     # per-regime z-score, training engines
sel = (df.unit == 1).to_numpy()
e = df[sel]
fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.6), sharex=True, layout="constrained")
for s, c in zip(["s2", "s4", "s11"], [NAVY, LIGHT, GREY]):
    axes[0].plot(e.cycle, xs[sel, data.SENSORS.index(s)], color=c, lw=1.6, label=s)
axes[0].set_title("FD001 engine 1: 3 of the 14 sensors, as the model sees them", loc="left", fontsize=17)
axes[0].set_ylabel("Scaled sensor value")
axes[0].legend(ncol=3, fontsize=14, loc="upper left")
rul = np.minimum(len(e) - e.cycle.to_numpy(), data.CAP)        # = make_windows label: min(n - t, CAP)
assert e.cycle.to_numpy()[0] == 1 and (np.diff(e.cycle.to_numpy()) == 1).all()
axes[1].plot(e.cycle, rul, color=NAVY, lw=3)
axes[1].set_title("Target: remaining useful life, capped at 125", loc="left")
axes[1].set_ylabel("RUL (cycles)")
axes[1].set_xlabel("Cycle")
for ax in axes:
    grid(ax)
save(fig, "sensors.png")
print("charts written to", OUT, "- all values match poster/poster_numbers.json")
