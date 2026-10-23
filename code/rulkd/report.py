"""Tables and plots (training-protocol.md, sections 14 and 17.3), built only from result files.

    python -m rulkd.report --out results

Table 1: every condition, model and arm, mean and sd over seeds, with the cost columns.
Table 2: per-seed paired difference of each distilled arm from the student alone, 95% bootstrap
interval, seeds better, the teacher's gap over the student alone, and the verdict wording of section 14.
Table 3: ensemble gaps of section 17.3 (ensemble over one member, ensemble over the student alone).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ORDER = {"T": 0, "ET": 1, "A": 2, "ES_A": 3, "B": 4, "ES_B": 5, "C": 6, "ES_C": 7, "D": 8, "ES_D": 9}
ARM_ORDER = {a: i for i, a in enumerate(["alone", "ensemble", "kd_out", "kd_attn", "self", "kd_out_ET",
                                         "kd_attn_ET", "kd_out_ES", "kd_attn_ES"])}
COND_ORDER = {"main": 0, "A1": 1, "A2_f0.25": 2, "A2_f0.5": 3}
STUDENTS = ["A", "B", "C", "D"]
MARGIN = 0.3

# reference categorical palette (light), validated with the dataviz validator; markers carry identity too
ARM_STYLE = {"alone": ("#2a78d6", "o"), "kd_out": ("#eb6834", "s"), "kd_attn": ("#1baf7a", "^"),
             "self": ("#eda100", "D")}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def bootstrap_ci(diffs, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(diffs, size=(n, len(diffs)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verdict(gap, alone_sd, d, hi):
    if gap <= alone_sd:
        return "nothing to distil"
    if d.mean() <= -MARGIN and hi < 0:
        return "helps"
    return "no detectable effect"


def table1(df, costs):
    t1 = df.groupby(["condition", "dataset", "model", "arm"]).agg(
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), score=("score", "mean"),
        score_sd=("score", "std"), val_rmse=("val_rmse", "mean"), n_seeds=("seed", "nunique")).reset_index()
    for col in ("params", "size_mb", "flops", "inference_ms"):
        t1[col] = t1.model.map(lambda m: costs[m][col])
    t1["_o"] = (t1.condition.map(COND_ORDER) * 10000 + t1.model.map(ORDER) * 100 + t1.arm.map(ARM_ORDER))
    t1 = t1.sort_values(["dataset", "_o"]).drop(columns="_o")
    return t1[["condition", "dataset", "model", "arm", "rmse", "rmse_sd", "score", "score_sd", "val_rmse",
               "params", "size_mb", "flops", "inference_ms", "n_seeds"]]


def per_seed(df, cond, ds, model, arm):
    g = df[(df.condition == cond) & (df.dataset == ds) & (df.model == model) & (df.arm == arm)]
    return g.set_index("seed").rmse


def table2(df):
    rows = []
    comparisons = [("main", "main", ["kd_out", "kd_attn", "self"], lambda m: ("main", "T", "alone")),
                   ("A1", "main", ["kd_out_ET", "kd_attn_ET"], lambda m: ("A1", "ET", "ensemble")),
                   ("A1", "main", ["kd_out_ES", "kd_attn_ES"], lambda m: ("A1", "ES_" + m, "ensemble"))]
    for cond in sorted(c for c in df.condition.unique() if c.startswith("A2")):
        comparisons.append((cond, cond, ["kd_out", "kd_attn"], lambda m: ("main", "T", "alone")))
    for ds in sorted(df.dataset.unique()):
        for cond, base_cond, arms, teacher_of in comparisons:
            for m in STUDENTS:
                alone = per_seed(df, base_cond, ds, m, "alone")
                if alone.empty:
                    continue
                t = per_seed(df, *((teacher_of(m)[0], ds) + teacher_of(m)[1:]))
                gap = alone.mean() - t.mean()
                for arm in arms:
                    k = per_seed(df, cond, ds, m, arm)
                    d = (k - alone).dropna().to_numpy()
                    if len(d) == 0:
                        continue
                    lo, hi = bootstrap_ci(d)
                    rows.append({"condition": cond, "dataset": ds, "model": m, "arm": arm,
                                 "teacher": teacher_of(m)[1], "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi,
                                 "seeds_better": int((d < 0).sum()), "n_seeds": len(d),
                                 "teacher_gap": gap, "alone_sd": alone.std(),
                                 "verdict": verdict(gap, alone.std(), d, hi),
                                 "per_seed": " ".join("%.2f" % v for v in d)})
    return pd.DataFrame(rows)


def table3(df):
    rows = []
    for ds in sorted(df.dataset.unique()):
        pairs = [("ET", "T", "single teacher T")] + [("ES_" + m, m, "single student %s alone" % m) for m in STUDENTS]
        pairs += [("ET", m, "student %s alone" % m) for m in STUDENTS]
        for ens, ref, label in pairs:
            e = per_seed(df, "A1", ds, ens, "ensemble")
            r = per_seed(df, "main", ds, ref, "alone")
            d = (e - r).dropna().to_numpy()
            if len(d) == 0:
                continue
            lo, hi = bootstrap_ci(d)
            rows.append({"dataset": ds, "ensemble": ens, "against": label, "mean_diff": d.mean(), "ci_low": lo,
                         "ci_high": hi, "seeds_better": int((d < 0).sum()), "n_seeds": len(d)})
    return pd.DataFrame(rows)


def _axes_style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)


def table4(ref):
    """Reference rows (decision log D-039): GBT and MLP through the same pipeline, mean and sd over seeds."""
    return ref.groupby(["dataset", "model"]).agg(
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), score=("score", "mean"), score_sd=("score", "std"),
        val_rmse=("val_rmse", "mean"), params=("params", "median"), n_seeds=("seed", "nunique")).reset_index()


def plots(t1, t2, out, t4=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelcolor": TEXT, "text.color": TEXT,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
    datasets = sorted(t1.dataset.unique())
    main = t1[t1.condition == "main"]

    # Figure 1 and 2: accuracy against size and against CPU time (main grid)
    for xcol, xlabel, logx in (("params", "parameters (log scale)", True),
                               ("inference_ms", "CPU inference time per window (ms)", False)):
        fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 3.8), squeeze=False)
        for ax, ds in zip(axes[0], datasets):
            g = main[main.dataset == ds]
            for arm, (color, marker) in ARM_STYLE.items():
                ga = g[(g.model != "T") & (g.arm == arm)].sort_values(xcol)
                if ga.empty:
                    continue
                ax.errorbar(ga[xcol], ga.rmse, yerr=ga.rmse_sd, color=color, marker=marker, markersize=6,
                            linewidth=2 if len(ga) > 1 else 0, capsize=3, elinewidth=1, label=arm)
            if t4 is not None:
                for _, r in t4[t4.dataset == ds].iterrows():
                    ax.axhline(r.rmse, color=MUTED, linewidth=1, linestyle="--" if r.model == "MLP" else "-.")
                    ax.annotate("%s %.1f" % (r.model, r.rmse), (1, r.rmse), xycoords=("axes fraction", "data"),
                                ha="right", va="bottom", fontsize=8, color=MUTED)
            tr = g[g.model == "T"]
            ax.errorbar(tr[xcol], tr.rmse, yerr=tr.rmse_sd, color=TEXT, marker="*", markersize=10, linewidth=0,
                        capsize=3, elinewidth=1, label="teacher T")
            if logx:
                ax.set_xscale("log")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("test RMSE (cycles), mean ± sd")
            ax.set_title(ds, loc="left")
            _axes_style(ax)
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, 1))  # legend below the panels, clear of every data point
        fig.savefig(os.path.join(out, "fig_rmse_vs_%s.png" % xcol), dpi=200)
        plt.close(fig)

    # Figure 3: paired effect of each distilled arm with its 95% interval, per condition
    if not t2.empty:
        conds = [c for c in COND_ORDER if c in set(t2.condition)]
        fig, axes = plt.subplots(len(datasets), len(conds), figsize=(3.4 * len(conds), 3.4 * len(datasets)),
                                 squeeze=False, sharex=True)
        for i, ds in enumerate(datasets):
            for j, cond in enumerate(conds):
                ax = axes[i][j]
                g = t2[(t2.dataset == ds) & (t2.condition == cond)].reset_index(drop=True)
                ys = np.arange(len(g))[::-1]
                for y, (_, r) in zip(ys, g.iterrows()):
                    color, marker = ARM_STYLE.get(r.arm.split("_E")[0], (MUTED, "o"))
                    ax.plot([r.ci_low, r.ci_high], [y, y], color=color, linewidth=2)
                    ax.plot(r.mean_diff, y, marker=marker, color=color, markersize=6)
                ax.set_yticks(ys)
                ax.set_yticklabels(["%s %s" % (r.model, r.arm) for _, r in g.iterrows()], fontsize=8)
                ax.axvline(0, color=MUTED, linewidth=1)
                for x in (-MARGIN, MARGIN):
                    ax.axvline(x, color=MUTED, linewidth=1, linestyle="--")
                ax.set_title("%s · %s" % (ds, cond), loc="left", fontsize=10)
                _axes_style(ax)
                if i == len(datasets) - 1:
                    ax.set_xlabel("distilled − alone (test RMSE)")
        fig.text(0.01, 0.005, "Mean paired difference over seeds with 95% bootstrap interval; negative = distillation "
                 "better; dashed lines = ±0.3 margin of section 14.", fontsize=8, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(os.path.join(out, "fig_paired_effects.png"), dpi=200)
        plt.close(fig)

    # Figure 5 (exploratory, decision log F-016): effect of each distilled arm against its teacher's lead
    if not t2.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
        cond_marker = {"main": "o", "A1": "D", "A2_f0.25": "v", "A2_f0.5": "^"}
        for ax, fam in zip(axes, ("kd_out", "kd_attn")):
            g = t2[t2.arm.str.replace("_ET", "").str.replace("_ES", "") == fam]
            color = ARM_STYLE[fam][0]
            for cond, gc in g.groupby("condition"):
                ax.errorbar(gc.teacher_gap, gc.mean_diff, yerr=[gc.mean_diff - gc.ci_low, gc.ci_high - gc.mean_diff],
                            fmt=cond_marker[cond], color=color, markersize=5, elinewidth=0.8, capsize=0,
                            alpha=0.9, label=cond)
            r = np.corrcoef(g.teacher_gap, g.mean_diff)[0, 1]
            ax.axhline(0, color=MUTED, linewidth=1)
            ax.axvline(0, color=MUTED, linewidth=1, linestyle=":")
            ax.set_title("%s  (r = %.2f, %d cells)" % (fam, r, len(g)), loc="left")
            ax.set_xlabel("teacher's lead over the student alone (test RMSE)")
            _axes_style(ax)
        axes[0].set_ylabel("distilled − alone (test RMSE)")
        axes[1].legend(frameon=False, fontsize=8, title="condition", title_fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_effect_vs_teacher_gap.png"), dpi=200)
        plt.close(fig)

    # Figure 4: accuracy against the fraction of training engines (A2), one panel per student size
    a2 = t1[t1.condition.str.startswith("A2")]
    if not a2.empty:
        fig, axes = plt.subplots(len(datasets), len(STUDENTS), figsize=(3.2 * len(STUDENTS), 3.0 * len(datasets)),
                                 squeeze=False)
        for i, ds in enumerate(datasets):
            teacher = main[(main.dataset == ds) & (main.model == "T")].rmse.iloc[0]
            for j, m in enumerate(STUDENTS):
                ax = axes[i][j]
                for arm in ("alone", "kd_out", "kd_attn"):
                    color, marker = ARM_STYLE[arm]
                    pts = []
                    for cond, f in (("A2_f0.25", 0.25), ("A2_f0.5", 0.5), ("main", 1.0)):
                        r = t1[(t1.condition == cond) & (t1.dataset == ds) & (t1.model == m) & (t1.arm == arm)]
                        if len(r):
                            pts.append((f, r.rmse.iloc[0], r.rmse_sd.iloc[0]))
                    if pts:
                        f, y, e = zip(*pts)
                        ax.errorbar(f, y, yerr=e, color=color, marker=marker, markersize=6, linewidth=2, capsize=3,
                                    elinewidth=1, label=arm)
                ax.axhline(teacher, color=TEXT, linewidth=1, linestyle=":", label="teacher T (all engines)")
                ax.set_xticks([0.25, 0.5, 1.0])
                ax.set_title("%s · student %s" % (ds, m), loc="left", fontsize=10)
                _axes_style(ax)
                if i == len(datasets) - 1:
                    ax.set_xlabel("fraction of training engines")
                if j == 0:
                    ax.set_ylabel("test RMSE (cycles)")
        handles = {}
        for ax in axes.flat:
            for h, label in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(label, h)
        fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(handles), frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(os.path.join(out, "fig_engine_fraction.png"), dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.out, "test_metrics.csv"))
    with open(os.path.join(args.out, "costs.json")) as f:
        costs = json.load(f)["models"]
    t1, t2, t3 = table1(df, costs), table2(df), table3(df)
    ref_path = os.path.join(args.out, "test_metrics_reference.csv")
    t4 = table4(pd.read_csv(ref_path)) if os.path.exists(ref_path) else None
    if t4 is not None:
        t4.to_csv(os.path.join(args.out, "table4.csv"), index=False)
    t1.to_csv(os.path.join(args.out, "table1.csv"), index=False)
    t2.to_csv(os.path.join(args.out, "table2.csv"), index=False)
    t3.to_csv(os.path.join(args.out, "table3.csv"), index=False)
    plots(t1, t2, args.out, t4)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(t1.round(3).to_string(index=False))
    print(t2.drop(columns="per_seed").round(3).to_string(index=False))
    print(t3.round(3).to_string(index=False))
    if t4 is not None:
        print(t4.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
