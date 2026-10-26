"""Amendment F (training-protocol.md, section 22): given the cycle number too, is the teacher better than its students?

Validation only; never opens a test file. T at its section 20 setting is run on seeds 6-10 with the cycle number
as an extra input; the students' age runs are the section 21 runs. Every run is skipped if its result file exists;
--max-hours stops before a new run. Then the section 19.5 rule is applied to the age arm (section 22.4).

    python -m rulkd.teacher_age --out results --max-hours 11

Writes teacher_age_runs.csv (one row per model, subset and seed, with and without the cycle number),
teacher_age_table.csv and teacher_age_report.txt.
"""
import argparse
import json
import os
import time

import pandas as pd

from . import age_control as ac, grid, teacher_extend as te, teacher_report, teacher_search as ts
from .report import MARGIN

SEEDS = ac.SEEDS                                    # 6-10, as sections 20 and 21


def t_cfgs(meta):
    """The section 20 setting of T on seeds 6-10, with the cycle number."""
    return [dict(c, age=True) for ds in ts.DATASETS for c in te.cfgs(ds, "T", meta["settings"][ds]["T"], SEEDS)]


def _load(out, cfg):
    with open(os.path.join(out, ts._name(**cfg) + ".json")) as f:
        return json.load(f)


def runs(out, meta):
    """One row per (dataset, model, seed 6-10): the age run and the section 20 run of the same setting."""
    rows = []
    for ds in ts.DATASETS:
        for m in ts.MODELS:
            for c in te.cfgs(ds, m, meta["settings"][ds][m], SEEDS):
                r, r0 = _load(out, dict(c, age=True)), _load(out, c)
                rows.append({"dataset": ds, "model": m, "seed": c["seed"], "val_rmse": r["val_rmse"],
                             "val_rmse_without": r0["val_rmse"], "train_rmse_eval": r["train_rmse_eval"],
                             "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "params": r["params"],
                             "name": r["name"]})
    return pd.DataFrame(rows)


def teacher_gain(df, ds):
    """For information (section 22.4): the section 21.4 quantities for T."""
    v = df[(df.dataset == ds) & (df.model == "T")].set_index("seed")
    assert len(v) == len(SEEDS)
    sd = float(v.val_rmse_without.std())
    delta = float(v.val_rmse_without.mean() - v.val_rmse.mean())
    wins = int((v.val_rmse < v.val_rmse_without).sum())
    return {"dataset": ds, "mean_without": float(v.val_rmse_without.mean()), "sd_without": sd,
            "mean_with": float(v.val_rmse.mean()), "sd_with": float(v.val_rmse.std()), "delta": delta,
            "margin": max(MARGIN, sd), "wins_with": wins, "materially_helps": delta >= max(MARGIN, sd) and wins >= 4}


def report(out):
    meta = ac.load_frozen(out)
    df = runs(out, meta)
    decisions, students, gains = [], [], []
    for ds in ts.DATASETS:
        d, s = teacher_report.decide(df, ds)              # the section 19.5 rule on the age arm
        d["outcome"] = "F1" if d["verdict"] == "teacher established" else "F2"
        decisions.append(d)
        students += s
        gains.append(teacher_gain(df, ds))
    detail = df.groupby(["dataset", "model"], sort=False).agg(
        params=("params", "first"), val=("val_rmse", "mean"), val_sd=("val_rmse", "std"),
        val_without=("val_rmse_without", "mean"), train=("train_rmse_eval", "mean"),
        best_epochs=("best_epoch", lambda e: " ".join(str(x) for x in e)),
        epochs_run=("epochs_run", lambda e: " ".join(str(x) for x in e)),
        hit_cap=("epochs_run", lambda e: int((e >= ts.MAX_EPOCHS).sum()))).reset_index()
    df.to_csv(os.path.join(out, "teacher_age_runs.csv"), index=False)
    detail.to_csv(os.path.join(out, "teacher_age_table.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        text = ("Section 22 (validation only), seeds %s, every model with the cycle number\n\n"
                "Decision (section 19.5 rule on the age arm)\n%s\n\nTeacher lead over each age-given student\n%s\n\n"
                "For information: T's gain from the cycle number (section 21.4 quantities)\n%s\n\nRuns\n%s\n") % (
            SEEDS, pd.DataFrame(decisions).round(3).to_string(index=False),
            pd.DataFrame(students).round(3).to_string(index=False),
            pd.DataFrame(gains).round(3).to_string(index=False), detail.round(3).to_string(index=False))
    with open(os.path.join(out, "teacher_age_report.txt"), "w") as f:
        f.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else None
    g = ts._Grid(args.out, args.data, [], ts.MAX_EPOCHS, verbose=args.verbose, deadline=deadline)
    meta = ac.load_frozen(args.out)
    # the section 20 runs and the section 21 age-arm students must already exist (section 22.2)
    for c in te.confirm_cfgs(meta) + ac.cfgs(meta, True):
        assert os.path.exists(os.path.join(args.out, ts._name(**c) + ".json")), ts._name(**c)
    finished = False
    try:
        print("== T with the cycle number, seeds %s" % SEEDS, flush=True)
        for c in t_cfgs(meta):
            g.run(**c)
        finished = True
    except grid.TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % args.max_hours, flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)
    if finished:
        report(args.out)


if __name__ == "__main__":
    main()
