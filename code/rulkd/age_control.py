"""Amendment E (training-protocol.md, section 21): do the students gain from the engine's age (cycle number)?

Validation only; never opens a test file. Each student at its section 20 setting is run on seeds 6-10 with the
cycle number as an extra input; the runs without it are the section 20 confirmation runs. Every run is skipped if
its result file exists; --max-hours stops before a new run. Then the section 21.4 rule is applied.

    python -m rulkd.age_control --out results --max-hours 11

Writes age_control_runs.csv (one row per student, subset, seed and arm), age_control_table.csv and
age_control_report.txt.
"""
import argparse
import json
import os
import time

import pandas as pd

from . import grid, teacher_extend as te, teacher_search as ts
from .report import MARGIN

STUDENTS = ["D", "A", "B", "C"]
SEEDS = te.SEEDS                                    # 6-10, as the section 20 confirmation


def cfgs(meta, age):
    """The section 20 setting of every student on seeds 6-10, with (age True) or without the cycle number."""
    out = []
    for ds in ts.DATASETS:
        for m in STUDENTS:
            for c in te.cfgs(ds, m, meta["settings"][ds][m], SEEDS):
                out.append(dict(c, age=True) if age else c)
    return out


def load_frozen(out):
    meta = te.load_frozen(out)                        # hash checked
    assert meta["seeds"] == SEEDS and (meta["max_epochs"], meta["patience"]) == (ts.MAX_EPOCHS, ts.PATIENCE)
    return meta


def _load(out, cfg):
    with open(os.path.join(out, ts._name(**cfg) + ".json")) as f:
        return json.load(f)


def runs(out, meta):
    rows = []
    for arm, age in (("without", False), ("with", True)):
        for c in cfgs(meta, age):
            r = _load(out, c)
            rows.append({"dataset": c["dataset"], "model": c["model"], "seed": c["seed"], "arm": arm,
                         "val_rmse": r["val_rmse"], "train_rmse_eval": r["train_rmse_eval"],
                         "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "params": r["params"],
                         "name": r["name"]})
    return pd.DataFrame(rows)


def decide(df, ds):
    """Section 21.4 for one subset: per student, delta = mean(without) - mean(with), wins of the age arm, and
    'materially helps' if delta >= max(0.3, sd(without)) and wins >= 4; the outcome is read on S*, the student
    with the lowest mean without age (ties towards the order of STUDENTS)."""
    g = df[df.dataset == ds]
    rows = []
    for m in STUDENTS:
        v = g[g.model == m].pivot(index="seed", columns="arm", values="val_rmse")
        assert len(v) == len(SEEDS) and v.notna().all().all()
        sd = float(v["without"].std())
        delta = float(v["without"].mean() - v["with"].mean())
        wins = int((v["with"] < v["without"]).sum())
        rows.append({"dataset": ds, "student": m, "mean_without": float(v["without"].mean()), "sd_without": sd,
                     "mean_with": float(v["with"].mean()), "sd_with": float(v["with"].std()), "delta": delta,
                     "margin": max(MARGIN, sd), "wins_with": wins,
                     "materially_helps": delta >= max(MARGIN, sd) and wins >= 4})
    s_star = min(rows, key=lambda r: (round(r["mean_without"], 6), STUDENTS.index(r["student"])))
    outcome = "E1" if s_star["materially_helps"] else "E2"
    return {"dataset": ds, "s_star": s_star["student"], "delta": s_star["delta"], "margin": s_star["margin"],
            "wins_with": s_star["wins_with"], "outcome": outcome}, rows


def teacher_rows(out, meta, df):
    """For information only (section 21.4): each age-arm student against the section 20 T on the same seeds."""
    rows = []
    for ds in ts.DATASETS:
        t = {c["seed"]: _load(out, c)["val_rmse"] for c in te.cfgs(ds, "T", meta["settings"][ds]["T"], SEEDS)}
        t_mean = sum(t.values()) / len(t)
        for m in STUDENTS:
            g = df[(df.dataset == ds) & (df.model == m) & (df.arm == "with")].set_index("seed").val_rmse
            rows.append({"dataset": ds, "student_with_age": m, "teacher_mean": t_mean, "student_mean": g.mean(),
                         "teacher_lead": g.mean() - t_mean, "teacher_wins": int(sum(t[s] < g[s] for s in SEEDS))})
    return pd.DataFrame(rows)


def report(out):
    meta = load_frozen(out)
    df = runs(out, meta)
    decisions, students = [], []
    for ds in ts.DATASETS:
        d, s = decide(df, ds)
        decisions.append(d)
        students += s
    detail = df.groupby(["dataset", "model", "arm"]).agg(
        params=("params", "first"), best_epochs=("best_epoch", lambda e: " ".join(str(x) for x in e)),
        epochs_run=("epochs_run", lambda e: " ".join(str(x) for x in e)),
        hit_cap=("epochs_run", lambda e: int((e >= ts.MAX_EPOCHS).sum())),
        train=("train_rmse_eval", "mean")).reset_index()
    tab = pd.DataFrame(students)
    df.to_csv(os.path.join(out, "age_control_runs.csv"), index=False)
    tab.to_csv(os.path.join(out, "age_control_table.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        text = ("Section 21 (validation only), seeds %s\n\nPer student (section 21.4)\n%s\n\nOutcome on S*\n%s\n\n"
                "Runs\n%s\n\nFor information: age-arm students against the section 20 T\n%s\n") % (
            SEEDS, tab.round(3).to_string(index=False), pd.DataFrame(decisions).round(3).to_string(index=False),
            detail.round(3).to_string(index=False), teacher_rows(out, meta, df).round(3).to_string(index=False))
    with open(os.path.join(out, "age_control_report.txt"), "w") as f:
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
    meta = load_frozen(args.out)
    for c in cfgs(meta, False):                        # the without-age arm must already exist (section 21.2)
        assert os.path.exists(os.path.join(args.out, ts._name(**c) + ".json")), ts._name(**c)
    finished = False
    try:
        print("== age arm, seeds %s" % SEEDS, flush=True)
        for c in cfgs(meta, True):
            g.run(**c)
        finished = True
    except grid.TimeUp:
        print("time guard: stopped after %.2f h; restart with these results attached" % args.max_hours, flush=True)
    print("done: %d new runs in %.1f min" % (g.n_new, (time.time() - t0) / 60), flush=True)
    if finished:
        report(args.out)


if __name__ == "__main__":
    main()
