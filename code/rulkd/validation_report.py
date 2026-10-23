"""Validation-only summary of a finished grid (decision log D-034). Never opens a test file.

    python -m rulkd.validation_report --out results --seeds 0 1 2 3 4 5 6 7 8 9

Checks that every final run exists, prints the frozen settings and the tuning trials behind them,
and the validation RMSE of every model and arm over seeds, with the teacher gap of section 14
computed on validation data.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from . import grid

ORDER = ["T", "A", "B", "C", "D"]
ARMS = ["alone", "kd_out", "kd_attn", "self"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--csv", default=None, help="write the per-run table here")
    args = ap.parse_args()

    frozen_path = os.path.join(args.out, grid.FROZEN)
    with open(frozen_path + ".sha256") as f:
        assert f.read().strip() == grid.file_hash(frozen_path), "frozen settings were modified"
    with open(frozen_path) as f:
        meta = json.load(f)
    expected = grid.expected_final_runs(meta["settings"], meta["datasets"], args.seeds, meta["students"],
                                        meta["with_self"], meta["max_epochs"])
    missing = [r[4] for r in expected if not os.path.exists(os.path.join(args.out, r[4] + ".json"))]
    no_weights = [r[4] for r in expected if not os.path.exists(os.path.join(args.out, r[4] + ".pt"))]
    all_json = glob.glob(os.path.join(args.out, "*_s*_*.json"))
    print("result files: %d; expected final runs: %d; missing: %d; missing weights: %d" % (
        len(all_json), len(expected), len(missing), len(no_weights)))
    for m in missing[:10]:
        print("  missing", m)

    print("\nfrozen settings (sha256 verified):")
    for ds, per in meta["settings"].items():
        for m in ORDER:
            if m in per:
                print("  %s %s %s" % (ds, m, json.dumps(per[m], sort_keys=True)))

    runs = []
    for p in all_json:
        with open(p) as f:
            r = json.load(f)
        runs.append(r)
    devices = sorted({r["device"] for r in runs})
    print("\ndevices in result files:", devices, "| torch:", sorted({r["torch"] for r in runs}))

    rows = []
    for ds, model, arm, seed, name in expected:
        p = os.path.join(args.out, name + ".json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            r = json.load(f)
        rows.append({"dataset": ds, "model": model, "arm": arm, "seed": seed, "val_rmse": r["val_rmse"],
                     "train_rmse_eval": r["train_rmse_eval"], "best_epoch": r["best_epoch"],
                     "epochs_run": r["epochs_run"], "wall_seconds": r["wall_seconds"]})
    df = pd.DataFrame(rows)
    if args.csv:
        df.to_csv(args.csv, index=False)

    print("\nsanity gate (seed-0 tuned teacher, validation):")
    for ds in meta["datasets"]:
        t0 = df[(df.dataset == ds) & (df.model == "T") & (df.seed == 0)]
        if len(t0):
            print("  %s teacher val %.3f, limit %.1f" % (ds, t0.val_rmse.iloc[0], grid.GATE[ds]))

    pd.set_option("display.width", 200)
    for ds in meta["datasets"]:
        g = df[df.dataset == ds]
        summ = g.groupby(["model", "arm"]).agg(
            val=("val_rmse", "mean"), sd=("val_rmse", "std"), n=("seed", "nunique"),
            train=("train_rmse_eval", "mean"), best_ep=("best_epoch", "median"),
            ep=("epochs_run", "median"), sec=("wall_seconds", "mean")).reset_index()
        summ["o"] = summ.model.map(ORDER.index) * 10 + summ.arm.map(ARMS.index)
        print("\n%s - validation RMSE over seeds (mean, sd), training RMSE of kept model, epochs" % ds)
        print(summ.sort_values("o").drop(columns="o").round(3).to_string(index=False))

        t = g[g.model == "T"].set_index("seed").val_rmse
        print("\n%s - teacher gap on validation (student alone minus teacher, paired by seed)" % ds)
        for m in ORDER[1:]:
            a = g[(g.model == m) & (g.arm == "alone")].set_index("seed").val_rmse
            d = (a - t).dropna()
            if len(d):
                label = "teacher better" if d.mean() > a.std() else "nothing to distil (validation)"
                print("  %s: mean %+.3f, sd %.3f, teacher better in %d of %d seeds; alone sd %.3f -> %s" % (
                    m, d.mean(), d.std(), int((d > 0).sum()), len(d), a.std(), label))
        for arm in ("kd_out", "kd_attn", "self"):
            for m in ORDER[1:]:
                a = g[(g.model == m) & (g.arm == "alone")].set_index("seed").val_rmse
                k = g[(g.model == m) & (g.arm == arm)].set_index("seed").val_rmse
                d = (k - a).dropna()
                if len(d):
                    print("  %s %s minus alone: mean %+.3f, sd %.3f, better in %d of %d" % (
                        m, arm, d.mean(), d.std(), int((d < 0).sum()), len(d)))
    print("\nGPU hours of all result files: %.2f" % (sum(r["wall_seconds"] for r in runs) / 3600))


if __name__ == "__main__":
    main()
