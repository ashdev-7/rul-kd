"""Large, slide-sized versions of the four graphs in the final presentation, drawn from the result files.

    python verification-scripts/presentation_charts_2026_12_05.py <out_dir>

Fig 14 / 16: main grid (results/table1.csv, condition "main"), test RMSE mean +- sd over 10 seeds, with the
window-30 GBT and MLP reference rows (results/families_table.csv). Fig 15: results/costs.json. Fig 17: window-60
representative of each family, chosen by validation RMSE (results/families_table.csv). Every plotted value is
asserted against the numbers quoted on the slides.
"""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

ARM = {"alone": ("#2a78d6", "o", "student alone"), "kd_out": ("#eb6834", "s", "kd_out"),
       "kd_attn": ("#1baf7a", "^", "kd_attn"), "self": ("#eda100", "D", "self-distillation")}
INK, MUTED, GRID, NAVY = "#1e2761", "#52514e", "#e4e3df", "#1e2761"
plt.rcParams.update({"font.family": "Calibri", "font.size": 19, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#9a9a96",
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


t1 = [r for r in csv.DictReader(open(os.path.join(RES, "table1.csv"))) if r["condition"] == "main"]
fam = list(csv.DictReader(open(os.path.join(RES, "families_table.csv"))))
num = lambda r, k: float(r[k])  # noqa: E731


def row(ds, m, arm):
    return next(r for r in t1 if r["dataset"] == ds and r["model"] == m and r["arm"] == arm)


# checks against the slide text
assert round(num(row("FD001", "D", "alone"), "rmse"), 2) == 15.90 and round(num(row("FD001", "T", "alone"), "rmse"), 2) == 17.01
assert round(num(row("FD002", "D", "alone"), "rmse"), 2) == 14.30 and round(num(row("FD002", "T", "alone"), "rmse"), 2) == 17.55

# ---------- Fig 14 and 16 ----------
for xcol, xlabel, logx, name in (("params", "number of weights (log scale)", True, "fig14_rmse_vs_weights"),
                                 ("inference_ms", "CPU inference time per window, one thread (ms)", False,
                                  "fig16_rmse_vs_cpu_time")):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.3), sharey=True)
    for ax, ds in zip(axes, ("FD001", "FD002")):
        for arm, (c, mk, lab) in ARM.items():
            g = sorted([r for r in t1 if r["dataset"] == ds and r["model"] != "T" and r["arm"] == arm],
                       key=lambda r: num(r, xcol))
            if not g:
                continue
            ax.errorbar([num(r, xcol) for r in g], [num(r, "rmse") for r in g], yerr=[num(r, "rmse_sd") for r in g],
                        color=c, marker=mk, markersize=10, linewidth=2.5 if len(g) > 1 else 0, capsize=4,
                        elinewidth=1.3, label=lab)
        for model, ls in (("MLP", "--"), ("GBT", "-.")):
            r = next(r for r in fam if r["dataset"] == ds and r["model"] == model and r["window"] == "30")
            ax.axhline(num(r, "rmse"), color=MUTED, linewidth=1.4, linestyle=ls)
            ax.annotate("%s %.1f" % (model, num(r, "rmse")), (0.995, num(r, "rmse")), xycoords=("axes fraction", "data"),
                        ha="right", va="bottom", fontsize=17, color=MUTED)
        tr = row(ds, "T", "alone")
        ax.errorbar([num(tr, xcol)], [num(tr, "rmse")], yerr=[num(tr, "rmse_sd")], color="#111111", marker="*",
                    markersize=18, linewidth=0, capsize=4, elinewidth=1.3, label="teacher T")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(ds, loc="left", fontweight="bold", fontsize=21)
        style(ax)
    axes[0].set_ylabel("test RMSE (cycles), mean ± sd")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=18)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)
    plt.close(fig)

# ---------- Fig 15 ----------
costs = json.load(open(os.path.join(RES, "costs.json")))
M = ["T", "A", "B", "C", "D"]


def cost(m):
    return costs["models"][m]


assert [cost(m)["params"] for m in M] == [103489, 18625, 5217, 2993, 985]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
for ax, (key, title, logy, fmt) in zip(axes, (("params", "Weights (log scale)", True, "{:,.0f}"),
                                             ("flops", "FLOPs per window (log scale)", True, "{:,.0f}"),
                                             ("inference_ms", "CPU latency, one thread (ms)", False, "{:.2f}"))):
    v = [cost(m)[key] for m in M]
    ax.bar(M, v, color=NAVY, width=0.62)
    for i, x in enumerate(v):
        ax.text(i, x * (1.12 if logy else 1.0) + (0 if logy else 0.02), fmt.format(x), ha="center", va="bottom",
                fontsize=16, color=INK)
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(min(v) / 2, max(v) * 4)
    else:
        ax.set_ylim(0, max(v) * 1.2)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=20)
    style(ax)
    ax.grid(axis="x", visible=False)
axes[0].set_xlabel("T = teacher, A–D = students")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig15_costs.png"), dpi=220)
plt.close(fig)

# ---------- Fig 17 ----------
FAM = {"gbt": "GBT", "sensor_transformer": "Sensor-Transformer", "mlp": "MLP", "time_transformer": "Time-Transformer",
       "lstm": "LSTM"}
expect = {"FD001": {"GBT@60": 12.59, "Sensor-Transformer SA@60": 13.23, "MLP@60": 13.60,
                    "Time-Transformer D@60": 14.20, "LSTM LM@60": 14.46},
          "FD002": {"GBT@60": 11.83, "Sensor-Transformer SD@60": 12.19, "MLP@60": 12.80, "LSTM LM@60": 12.93,
                    "Time-Transformer D@60": 13.80}}
fig, axes = plt.subplots(1, 2, figsize=(16, 6.0))
for ax, ds in zip(axes, ("FD001", "FD002")):
    reps = []
    for fk, fname in FAM.items():
        g = [r for r in fam if r["dataset"] == ds and r["family"] == fk and r["window"] == "60"]
        best = min(g, key=lambda r: num(r, "val_rmse"))          # representative chosen on validation
        lab = "%s@60" % best["model"] if fk in ("gbt", "mlp") else "%s %s@60" % (fname, best["model"])
        reps.append((lab, num(best, "rmse"), num(best, "rmse_sd")))
    reps.sort(key=lambda x: x[1])
    assert {k: round(v, 2) for k, v, _ in reps} == expect[ds], (ds, reps)
    ys = list(range(len(reps)))[::-1]
    ax.barh(ys, [v for _, v, _ in reps], color=NAVY, height=0.62)
    for y, (_, v, _) in zip(ys, reps):
        ax.text(v + 0.06, y, "%.2f" % v, va="center", fontsize=17, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([k for k, _, _ in reps], fontsize=17)
    ax.set_xlim(10, 15.2)
    ax.set_xlabel("test RMSE (cycles), mean of 10 seeds")
    ax.set_title(ds, loc="left", fontweight="bold", fontsize=21)
    style(ax)
    ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig17_families.png"), dpi=220)
plt.close(fig)
print("written to", OUT)
