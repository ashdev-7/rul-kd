"""Validation-only summary of Amendment A (training-protocol.md, section 17). Never opens a test file.

    python -m rulkd.amend_validation --out results --seeds 0 1 2 3 4 5 6 7 8 9 --csv amend_validation_runs.csv

Checks that every amendment run exists, scores each ensemble on its seed's validation split, and prints
the validation RMSE of every condition, model and arm over seeds, the ensemble gaps of section 17.3 and
the paired difference of each distilled arm from its student alone.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from . import amend, data, evaluate_test, train

STUDENTS = ["A", "B", "C", "D"]


def paired(df, cond_a, model_a, arm_a, cond_b, model_b, arm_b, ds):
    def s(c, m, a):
        return df[(df.condition == c) & (df.dataset == ds) & (df.model == m) & (df.arm == a)].set_index("seed").val_rmse
    return (s(cond_a, model_a, arm_a) - s(cond_b, model_b, arm_b)).dropna()


def line(label, d):
    return "  %-34s mean %+.3f  sd %.3f  better in %2d of %d" % (label, d.mean(), d.std(), int((d < 0).sum()), len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--csv", default=None, help="write the per-run table here")
    args = ap.parse_args()
    data_dir = args.data or data.default_data_dir()

    meta = amend.load_frozen(args.out)
    rows = evaluate_test.all_rows(meta, args.seeds)
    missing = evaluate_test.missing_runs(args.out, rows)
    print("rows: %d (main %d, amendment %d); missing run files: %d" % (
        len(rows), sum(r[0] == "main" for r in rows), sum(r[0] != "main" for r in rows), len(missing)))
    if missing:
        raise SystemExit("missing, e.g. %s" % missing[:3])

    out, val_cache = [], {}
    for cond, ds, name, arm, seed, run in rows:
        net, results = train.load_teacher(args.out, run)
        if len(results) == 1:
            r = results[0]
            out.append({"condition": cond, "dataset": ds, "model": name, "arm": arm, "seed": seed,
                        "val_rmse": r["val_rmse"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                        "wall_seconds": r["wall_seconds"], "frac": r["cfg"].get("frac") or 1.0})
            continue
        if (ds, seed) not in val_cache:
            d = data.prepare(data_dir, ds, seed)
            val_cache[(ds, seed)] = (torch.from_numpy(d["x_val"]), torch.from_numpy(d["y_val"]))
        with torch.no_grad():
            v = train.rmse_cycles(net, *val_cache[(ds, seed)])
        members = [r["val_rmse"] for r in results]
        out.append({"condition": cond, "dataset": ds, "model": name, "arm": arm, "seed": seed, "val_rmse": v,
                    "best_epoch": np.nan, "epochs_run": np.nan, "wall_seconds": np.nan,
                    "frac": 1.0, "member_mean": float(np.mean(members)), "member_best": float(np.min(members))})
    df = pd.DataFrame(out)
    if args.csv:
        df.to_csv(args.csv, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 300)
    for ds in meta["datasets"]:
        g = df[df.dataset == ds]
        summ = g.groupby(["condition", "model", "arm"]).agg(
            val=("val_rmse", "mean"), sd=("val_rmse", "std"), n=("seed", "nunique"),
            best_ep=("best_epoch", "median")).reset_index()
        print("\n%s - validation RMSE over seeds" % ds)
        print(summ.round(3).to_string(index=False))

        print("\n%s - ensembles against single models (validation, paired by seed; negative = ensemble better)" % ds)
        print(line("ET - T (its member 0)", paired(df, "A1", "ET", "ensemble", "main", "T", "alone", ds)))
        e = g[(g.model == "ET")].set_index("seed")
        print(line("ET - mean of its 5 members", (e.val_rmse - e.member_mean)))
        for m in STUDENTS:
            print(line("ES_%s - %s alone" % (m, m), paired(df, "A1", "ES_" + m, "ensemble", "main", m, "alone", ds)))
        for m in STUDENTS:
            print(line("ET - %s alone (teacher gap, sign flipped)" % m,
                       paired(df, "A1", "ET", "ensemble", "main", m, "alone", ds)))

        print("\n%s - distilled arm minus student alone (validation, paired by seed)" % ds)
        for m in STUDENTS:
            for arm in ("kd_out_ET", "kd_attn_ET", "kd_out_ES", "kd_attn_ES"):
                print(line("A1 %s %s" % (m, arm), paired(df, "A1", m, arm, "main", m, "alone", ds)))
        for cond in ("A2_f0.25", "A2_f0.5"):
            for m in STUDENTS:
                print(line("%s %s alone - main alone" % (cond, m), paired(df, cond, m, "alone", "main", m, "alone", ds)))
                print(line("%s %s T - %s alone" % (cond, m, m), -paired(df, cond, m, "alone", "main", "T", "alone", ds)))
                for arm in ("kd_out", "kd_attn"):
                    print(line("%s %s %s" % (cond, m, arm), paired(df, cond, m, arm, cond, m, "alone", ds)))
    times = []
    for p in glob.glob(os.path.join(args.out, "*_s*_*.json")):
        with open(p) as f:
            times.append(json.load(f)["wall_seconds"])
    print("\nresult files: %d; GPU hours of all of them: %.2f" % (len(times), sum(times) / 3600))


if __name__ == "__main__":
    main()
