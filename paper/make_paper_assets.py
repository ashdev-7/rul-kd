"""Figures (vector PDF) and LaTeX tables for the IJPHM paper, generated only from results/ and paper/build/stats.json.

    python paper/analysis.py          (first; writes paper/build/stats.json)
    python paper/make_paper_assets.py -> paper/build/fig_*.pdf, paper/build/tab_*.tex, paper/build/numbers.json

No number is typed by hand: every table cell is computed here from the result files. numbers.json lists every
value used, for paper/check_paper_numbers.py. Figures follow the IJPHM rules: no frame outside the axes, no
background, no 3-D, markers as well as colour, readable in grayscale.
"""
import csv
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, B = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper", "build")
os.makedirs(B, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
K, G1, G2 = "#000000", "#555555", "#999999"
S, STU, MODELS, FR = ["FD001", "FD002", "FD003"], ["A", "B", "C", "D"], ["T", "A", "B", "C", "D"], ["0.1", "0.25", "0.5"]
FRL = {"0.1": "10\\%", "0.25": "25\\%", "0.5": "50\\%"}
NUM = {}                                                   # every value written into the paper's tables


def note(key, v):
    NUM[key] = v
    return v


runs = list(csv.DictReader(open(os.path.join(RES, "fewer_test_runs.csv"))))
R = defaultdict(list)
for r in runs:
    R[(r["dataset"], r["frac"], r["model"], r["arm"])].append(r)
for v in R.values():
    v.sort(key=lambda r: int(r["seed"]))
    assert [int(r["seed"]) for r in v] == [6, 7, 8, 9, 10]
test = lambda k: [float(r["test_rmse"]) for r in R[k]]
val = lambda k: [float(r["val_rmse"]) for r in R[k]]
full = lambda d, m: (d, "1.0", m, "T_full" if m == "T" else "alone")
costs = json.load(open(os.path.join(RES, "costs.json")))
C = costs["models"]
stats = json.load(open(os.path.join(B, "stats.json")))


def save(fig, name):
    fig.savefig(os.path.join(B, name))
    plt.close(fig)


# ================= Table: models and cost =================
DIMS = {"T": (64, 3, 4), "A": (32, 2, 4), "B": (16, 2, 2), "C": (16, 1, 2), "D": (8, 1, 2)}
lines = []
for m in MODELS:
    d, L, h = DIMS[m]
    assert 48 * d + 1 + L * (8 * d * d + 11 * d) == C[m]["params"]
    lines.append(f"{'Teacher $T$' if m == 'T' else 'Student $' + m + '$'} & {d} & {L} & {h} & "
                 f"{C[m]['params']:,} & {C[m]['params'] / C['T']['params'] * 100:.1f} & "
                 f"{C[m]['size_mb']:.3f} & {C[m]['flops'] / 1e6:.3f} & {C[m]['inference_ms']:.2f} \\\\")
    note(f"cost {m}", C[m])
open(os.path.join(B, "tab_models.tex"), "w").write("\n".join(lines) + "\n")
note("ratio params", C["T"]["params"] / C["D"]["params"])
note("ratio flops", C["T"]["flops"] / C["D"]["flops"])
note("ratio ms", C["T"]["inference_ms"] / C["D"]["inference_ms"])

# ================= Table: full data (validation decision + test) =================
lines = []
for d in S:
    tv = val(full(d, "T"))
    means = {m: st.mean(val(full(d, m))) for m in STU}
    star = min(STU, key=lambda m: means[m])
    sv = val(full(d, star))
    margin = max(0.3, st.stdev(sv))
    lead = st.mean(sv) - st.mean(tv)
    wins = sum(t < s for t, s in zip(tv, sv))
    est = lead >= margin and wins >= 4
    note(f"full {d}", {"T": st.mean(tv), "S*": star, "S*mean": st.mean(sv), "margin": margin, "lead": lead,
                       "wins": wins, "established": est})
    te = {m: (st.mean(test(full(d, m))), st.stdev(test(full(d, m)))) for m in MODELS}
    note(f"full test {d}", te)
    lines.append(f"{d} & {st.mean(tv):.2f} & ${star}$ {st.mean(sv):.2f} & ${lead:+.2f}$ & {margin:.2f} & {wins}/5 & "
                 + " & ".join(f"{te[m][0]:.2f}" for m in MODELS) + " \\\\")
open(os.path.join(B, "tab_full.tex"), "w").write("\n".join(lines) + "\n")

# ================= Table: verdict counts (validation and test) =================
vs = {(r["frac"], r["arm"]): r for r in csv.DictReader(open(os.path.join(RES, "fewer_summary_FD001-FD002-FD003.csv")))}
ts = {(r["frac"], r["arm"]): r for r in csv.DictReader(open(os.path.join(RES, "fewer_test_summary.csv")))}
ARMS = [("kd_attn_T_full", "Attention KD", "$T_{\\mathrm{full}}$"), ("kd_out_T_full", "Output KD", "$T_{\\mathrm{full}}$"),
        ("kd_attn_S_full", "Attention KD", "$S_{\\mathrm{full}}$"), ("kd_out_S_full", "Output KD", "$S_{\\mathrm{full}}$"),
        ("kd_attn_T_f", "Attention KD", "$T_f$"), ("kd_out_T_f", "Output KD", "$T_f$")]
lines = []
for arm, loss, teacher in ARMS:
    cells = []
    for f in FR:
        v, t = vs[(f, arm)], ts[(f, arm)]
        note(f"count {f} {arm}", {"val": (int(v["helps"]), int(v["hurts"])), "test": (int(t["helps"]), int(t["hurts"]))})
        cells.append(f"{v['helps']}/{v['hurts']} & {t['helps']}/{t['hurts']}")
    lines.append(f"{teacher} & {loss} & " + " & ".join(cells) + " \\\\")
    if arm == "kd_out_T_full" or arm == "kd_out_S_full":
        lines.append("\\midrule")
open(os.path.join(B, "tab_counts.tex"), "w").write("\n".join(lines) + "\n")

# ================= Table: pooled effect with intervals =================
lines = []
for arm, loss, teacher in ARMS:
    cells = []
    for f in FR:
        e = stats["effects"][f"{f} {arm}"]
        cells.append(f"${e['mean']:+.2f}$ [${e['boot_lo']:+.2f}$, ${e['boot_hi']:+.2f}$] & {e['pairs_better']}")
    lines.append(f"{teacher} & {loss} & " + " & ".join(cells) + " \\\\")
    if arm in ("kd_out_T_full", "kd_out_S_full"):
        lines.append("\\midrule")
open(os.path.join(B, "tab_effects.tex"), "w").write("\n".join(lines) + "\n")

# ================= Table (appendix): every cell =================
eff = {(r["dataset"], r["frac"], r["model"], r["arm"]): r for r in csv.DictReader(open(os.path.join(RES, "fewer_test_effects.csv")))}
V = {"helps": "+", "hurts": "$-$", "no detectable difference": "$\\cdot$"}
lines = []
for d in S:
    for f in FR:
        for m in ["D", "C", "B", "A"]:
            a = eff[(d, f, m, "kd_attn_T_full")]
            o = eff[(d, f, m, "kd_out_T_full")]
            tf = st.mean(test((d, f, m, "kd_attn_T_f")))
            sf = st.mean(test((d, f, m, "kd_attn_S_full")))
            teach_f = st.mean(test((d, f, "T", "T_f")))
            assert abs(float(a["alone"]) - st.mean(test((d, f, m, "alone")))) < 1e-9
            lines.append(f"{d} & {FRL[f]} & ${m}$ & {float(a['alone']):.2f} & {float(a['arm_mean']):.2f}\\,{V[a['verdict']]} & "
                         f"{float(o['arm_mean']):.2f}\\,{V[o['verdict']]} & {sf:.2f} & {tf:.2f} & {teach_f:.2f} & "
                         f"{float(a['full_data']):.2f} \\\\")
            note(f"cell {d} {f} {m}", {"alone": float(a["alone"]), "attn": float(a["arm_mean"]), "out": float(o["arm_mean"]),
                                       "attn_S_full": sf, "attn_T_f": tf, "T_f": teach_f, "full": float(a["full_data"]),
                                       "va": a["verdict"], "vo": o["verdict"]})
        lines.append("\\addlinespace[2pt]")
open(os.path.join(B, "tab_cells.tex"), "w").write("\n".join(lines[:-1]) + "\n")

# ================= Pooled means used in text =================
for d in S:
    for f in FR + ["1.0"]:
        for arm in (["alone", "kd_attn_T_full", "kd_out_T_full", "kd_attn_T_f", "kd_attn_S_full"] if f != "1.0" else ["alone"]):
            note(f"pool {d} {f} {arm}", st.mean(st.mean(test((d, f, m, arm))) for m in STU))
for f in FR + ["1.0"]:
    for arm in (["alone", "kd_attn_T_full"] if f != "1.0" else ["alone"]):
        note(f"pool12 {f} {arm}", st.mean(st.mean(test((d, f, m, arm))) for d in S for m in STU))

# ================= Figure: full data, accuracy against size =================
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
for ax, d in zip(axes, S):
    x = [C[m]["params"] for m in MODELS]
    mu = [st.mean(test(full(d, m))) for m in MODELS]
    sd = [st.stdev(test(full(d, m))) for m in MODELS]
    ax.errorbar(x, mu, yerr=sd, fmt="-o", color=K, ms=3.5, capsize=2, lw=0.8, elinewidth=0.6)
    for xi, yi, m in zip(x, mu, MODELS):
        ax.annotate(f"${m}$", (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_title(d)
    ax.set_xlabel("Parameters (log scale)")
    ax.grid(axis="y", lw=0.3, color="#cccccc")
axes[0].set_ylabel("Test RMSE (cycles)")
save(fig, "fig_full.pdf")

# ================= Figure: RMSE against engine fraction, per subset =================
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=False)
pos = {"0.1": 0, "0.25": 1, "0.5": 2, "1.0": 3}
series = [("alone", "Student alone", "-o", K, "white"),
          ("kd_attn_T_full", "Attention KD from $T_{\\mathrm{full}}$", "-s", K, K),
          ("kd_attn_S_full", "Attention KD from $S_{\\mathrm{full}}$", "--^", G1, G1),
          ("kd_attn_T_f", "Attention KD from $T_f$", ":v", G2, G2)]
for ax, d in zip(axes, S):
    for arm, lab, sty, col, face in series:
        xs = [0, 1, 2] + ([3] if arm == "alone" else [])
        ys = [NUM[f"pool {d} {f} {arm}"] for f in FR] + ([NUM[f"pool {d} 1.0 alone"]] if arm == "alone" else [])
        ax.plot(xs, ys, sty, color=col, mfc=face, ms=3.5, label=lab)
    ax.set_xticks(range(4), ["10%", "25%", "50%", "100%"])
    ax.set_title(d)
    ax.set_xlabel("Training engines given to the student")
    ax.grid(axis="y", lw=0.3, color="#cccccc")
axes[0].set_ylabel("Test RMSE, mean of 4 students")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, handlelength=2.4, bbox_to_anchor=(0.5, -0.06))
fig.subplots_adjust(bottom=0.27)
save(fig, "fig_fractions.pdf")

# ================= Figure: pooled effects with intervals =================
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9), sharey=True, sharex=True)
lab = {"kd_attn_T_full": "Attn, $T_{\\mathrm{full}}$", "kd_out_T_full": "Out, $T_{\\mathrm{full}}$",
       "kd_attn_S_full": "Attn, $S_{\\mathrm{full}}$", "kd_out_S_full": "Out, $S_{\\mathrm{full}}$",
       "kd_attn_T_f": "Attn, $T_f$", "kd_out_T_f": "Out, $T_f$"}
order = [a for a, _, _ in ARMS][::-1]
for ax, f in zip(axes, FR):
    for i, arm in enumerate(order):
        e = stats["effects"][f"{f} {arm}"]
        mk = "o" if "attn" in arm else "s"
        ax.errorbar(e["mean"], i, xerr=[[e["mean"] - e["boot_lo"]], [e["boot_hi"] - e["mean"]]], fmt=mk, color=K,
                    mfc="white" if arm.endswith("_T_f") else K, ms=3.5, capsize=2, lw=0.8)
    ax.axvline(0, color=G1, lw=0.6, ls="--")
    ax.set_title(f"{f.replace('0.1', '10').replace('0.25', '25').replace('0.5', '50')}% of engines")
    ax.set_xlabel("RMSE drop vs student alone (cycles)")
    ax.set_yticks(range(len(order)), [lab[a] for a in order])
save(fig, "fig_effects.pdf")

# ================= Figure: error by true RUL =================
rb = stats["rul_bins"]
bins = list(rb["0.25 alone"].keys())
fig, ax = plt.subplots(figsize=(3.3, 2.1))
w = 0.38
xx = np.arange(len(bins))
ax.bar(xx - w / 2, [rb["0.25 alone"][b] for b in bins], w, color="white", edgecolor=K, lw=0.7, label="Student alone")
ax.bar(xx + w / 2, [rb["0.25 kd_attn_T_full"][b] for b in bins], w, color=G1, edgecolor=K, lw=0.7,
       label="Attention KD from $T_{\\mathrm{full}}$")
ax.set_xticks(xx, bins)
ax.set_xlabel("True RUL of the test engine (cycles)")
ax.set_ylabel("Test RMSE (cycles)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.grid(axis="y", lw=0.3, color="#cccccc")
ax.set_axisbelow(True)
save(fig, "fig_rulbins.pdf")
for f in FR:
    note(f"rulbins {f}", {"alone": rb[f"{f} alone"], "attn": rb[f"{f} kd_attn_T_full"], "n": rb[f"{f} alone n"]})
note("effects", stats["effects"])
json.dump(NUM, open(os.path.join(B, "numbers.json"), "w"), indent=1, default=str)
print("assets written to", B)
