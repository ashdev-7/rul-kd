"""Statistics for the paper, from the saved §25 runs (no training, no new test choices).

    set RULKD_DATA=<C-MAPSS folder>
    python paper/analysis.py

1. Re-predicts every §25 test run (results/fewer_test_runs.csv) from its saved weights and asserts that the
   per-engine predictions reproduce the stored test RMSE (|diff| < 1e-3). Predictions: paper/build/preds.npz.
2. Effect of each distillation arm per fraction, averaged over the 12 cells (3 subsets x 4 students):
   - mean paired difference (alone - arm) over 60 cell x seed pairs;
   - 95% interval from a two-level bootstrap: seeds resampled within each subset (shared by all cells of that
     subset, since a seed fixes the split), then test engines resampled within each subset (shared by all runs);
   - a linear mixed model: difference ~ 1, random intercept per cell (statsmodels MixedLM, REML);
   - an exact sign test over the 60 pairs (two-sided).
3. Error by true-RUL bin (test engines) for alone vs kd_attn from T_full, pooled over cells and seeds.
Outputs: paper/build/stats.json and printed tables. Descriptive and confirmatory roles are stated in the paper.
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from rulkd import data, train  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "build")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(1)

rows = list(csv.DictReader(open(os.path.join(RES, "fewer_test_runs.csv"))))
S, STU, FR = ["FD001", "FD002", "FD003"], ["A", "B", "C", "D"], ["0.1", "0.25", "0.5"]
SEEDS = [6, 7, 8, 9, 10]

# ---------- 1. per-engine predictions ----------
pp = os.path.join(OUT, "preds.npz")
if os.path.exists(pp):
    z = np.load(pp, allow_pickle=True)
    preds, truth = z["preds"].item(), z["truth"].item()
else:
    truth, xs = {}, {}
    for d in S:
        for s in SEEDS:
            x, y = data.prepare_test(data.default_data_dir(), d, s)
            xs[(d, s)], truth[(d, s)] = torch.from_numpy(x), y
    preds = {}
    for i, r in enumerate(rows):
        net, _ = train.load_run(RES, r["name"])
        with torch.no_grad():
            p = (net(xs[(r["dataset"], int(r["seed"]))]) * data.CAP).clamp(0, data.CAP).numpy().ravel()
        preds[r["name"]] = p
        if i % 200 == 0:
            print("predicted", i, "/", len(rows), flush=True)
    np.savez_compressed(pp, preds=preds, truth=truth)
worst = 0.0
for r in rows:
    e = preds[r["name"]] - truth[(r["dataset"], int(r["seed"]))]
    worst = max(worst, abs(float(np.sqrt(np.mean(e ** 2))) - float(r["test_rmse"])))
assert worst < 1e-3, worst
print(f"re-predicted {len(rows)} runs; largest |RMSE - stored| = {worst:.2e}")

by = {(r["dataset"], r["frac"], r["model"], r["arm"], int(r["seed"])): r["name"] for r in rows}
n_eng = {d: len(truth[(d, 6)]) for d in S}


def rmse_w(name, d, s, w):
    """RMSE of one run with engine weights w (bootstrap multiplicities)."""
    e = preds[name] - truth[(d, s)]
    return float(np.sqrt(np.sum(w * e ** 2) / np.sum(w)))


def diffs(f, arm, wts=None, seedmap=None):
    """Paired differences alone - arm for the 60 (cell, seed) pairs, optionally under resampled engines/seeds."""
    out = []
    for d in S:
        w = np.ones(n_eng[d]) if wts is None else wts[d]
        ss = SEEDS if seedmap is None else seedmap[d]
        for m in STU:
            for s in ss:
                a = rmse_w(by[(d, f, m, "alone", s)], d, s, w)
                b = rmse_w(by[(d, f, m, arm, s)], d, s, w)
                out.append(a - b)
    return np.array(out)


ARMS = ["kd_attn_T_full", "kd_out_T_full", "kd_attn_S_full", "kd_out_S_full", "kd_attn_T_f", "kd_out_T_f"]
rng = np.random.default_rng(0)
B = 2000
stats = {}
import statsmodels.formula.api as smf  # noqa: E402
import pandas as pd  # noqa: E402

for f in FR:
    for arm in ARMS:
        d0 = diffs(f, arm)
        boots = []
        for _ in range(B):
            seedmap = {d: list(rng.choice(SEEDS, 5)) for d in S}
            wts = {d: np.bincount(rng.integers(0, n_eng[d], n_eng[d]), minlength=n_eng[d]) for d in S}
            boots.append(diffs(f, arm, wts, seedmap).mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        cells = [f"{d}_{m}" for d in S for m in STU for _ in SEEDS]
        df = pd.DataFrame({"y": d0, "cell": cells})
        mm = smf.mixedlm("y ~ 1", df, groups=df["cell"]).fit(reml=True)
        ci = mm.conf_int().loc["Intercept"].tolist()
        pos = int((d0 > 0).sum())
        st = {"mean": float(d0.mean()), "boot_lo": float(lo), "boot_hi": float(hi),
              "mixed": float(mm.params["Intercept"]), "mixed_lo": float(ci[0]), "mixed_hi": float(ci[1]),
              "pairs_better": pos, "pairs": len(d0), "sign_p": float(binomtest(pos, len(d0)).pvalue)}
        stats[f"{f} {arm}"] = st
        print(f"{f:5s} {arm:15s} mean {st['mean']:+.2f} boot [{lo:+.2f}, {hi:+.2f}]  mixed {st['mixed']:+.2f} "
              f"[{ci[0]:+.2f}, {ci[1]:+.2f}]  better {pos}/60  sign p {st['sign_p']:.1e}", flush=True)

# ---------- 3. error by true-RUL bin (alone vs kd_attn_T_full) ----------
bins = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 125.1)]
rb = {}
for f in FR:
    for arm in ["alone", "kd_attn_T_full"]:
        acc = defaultdict(list)
        for d in S:
            for m in STU:
                for s in SEEDS:
                    e = preds[by[(d, f, m, arm, s)]] - truth[(d, s)]
                    t = truth[(d, s)]
                    for lo_, hi_ in bins:
                        k = (t >= lo_) & (t < hi_)
                        acc[f"{lo_:g}-{min(hi_, 125):g}"].extend((e[k] ** 2).tolist())
        rb[f"{f} {arm}"] = {k: float(np.sqrt(np.mean(v))) for k, v in acc.items()}
        rb[f"{f} {arm} n"] = {k: len(v) // 60 for k, v in acc.items()}
for f in FR:
    print(f, "RMSE by true-RUL bin  alone:", {k: round(v, 1) for k, v in rb[f"{f} alone"].items()})
    print(f, "                     kd_attn:", {k: round(v, 1) for k, v in rb[f"{f} kd_attn_T_full"].items()})
json.dump({"effects": stats, "rul_bins": rb, "bootstrap_B": B, "max_rmse_reproduction_error": worst},
          open(os.path.join(OUT, "stats.json"), "w"), indent=1)
print("written", os.path.join(OUT, "stats.json"))
