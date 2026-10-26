"""Section 19.5 decision rule, applied to the validation results of rulkd.teacher_search. Validation only.

    python -m rulkd.teacher_report --out results

Written before any section 19 result existed. Writes teacher_search_table.csv (every model and subset, seeds
1-5, with the section 7 settings alongside), teacher_search_trials.csv (every seed-0 trial) and
teacher_search_report.txt.
"""
import argparse
import json
import os

import pandas as pd

from . import grid, teacher_search as ts, train
from .report import MARGIN

STUDENTS = [m for m in ts.MODELS if m != "T"]


def section7_name(main_meta, ds, m, seed):
    hp = main_meta["settings"][ds][m]
    return train.run_name({**train.DEFAULTS, "dataset": ds, "model": m, "arm": "alone", "seed": seed,
                           "lr": hp["lr"], "dropout": hp["dropout"], "wd": hp["wd"],
                           "max_epochs": main_meta["max_epochs"]})


def _load(out, name):
    with open(os.path.join(out, name + ".json")) as f:
        return json.load(f)


def runs(out, meta, main_meta):
    """One row per (dataset, model, seed) for the section 19 setting and the section 7 setting."""
    rows = []
    for c in ts.confirm_cfgs(meta["settings"]):
        r = _load(out, ts._name(**c))
        s7 = _load(out, section7_name(main_meta, c["dataset"], c["model"], c["seed"]))
        rows.append({"dataset": c["dataset"], "model": c["model"], "seed": c["seed"],
                     "val_rmse": r["val_rmse"], "train_rmse_eval": r["train_rmse_eval"],
                     "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                     "val_rmse_s7": s7["val_rmse"], "best_epoch_s7": s7["best_epoch"]})
    return pd.DataFrame(rows)


def decide(df, ds):
    """Section 19.5: is T better than the best student S* by at least max(0.3, sd(S*)), in >= 4 of 5 seeds?"""
    g = df[df.dataset == ds]
    v = g.pivot(index="seed", columns="model", values="val_rmse")
    assert len(v) == len(ts.SEEDS) and v.notna().all().all()
    means = v.mean()
    s_star = min(STUDENTS, key=lambda m: (round(means[m], 6), ts.MODELS.index(m)))
    sd = float(v[s_star].std())
    margin = max(MARGIN, sd)
    lead = float(means[s_star] - means["T"])            # positive: the teacher is better
    wins = int((v["T"] < v[s_star]).sum())
    established = lead >= margin and wins >= 4
    per_student = []
    for m in STUDENTS:
        lead_m = float(means[m] - means["T"])
        per_student.append({"dataset": ds, "student": m, "student_mean": float(means[m]),
                            "student_sd": float(v[m].std()), "teacher_lead": lead_m,
                            "teacher_wins": int((v["T"] < v[m]).sum()),
                            "nothing_to_distil": not (lead_m > float(v[m].std()))})
    return {"dataset": ds, "teacher_mean": float(means["T"]), "teacher_sd": float(v["T"].std()),
            "best_student": s_star, "best_student_mean": float(means[s_star]), "best_student_sd": sd,
            "margin": margin, "teacher_lead": lead, "teacher_wins": wins,
            "verdict": "teacher established" if established else "teacher not established"}, per_student


def trial_rows(out, meta):
    rows = []
    for ds in ts.DATASETS:
        for m in ts.MODELS:
            hp = meta["settings"][ds][m]
            for step in (1, 2, 3):
                for c in ts.trials(ds, m, step, None if step == 1 else hp):
                    r = _load(out, ts._name(**c))
                    rows.append({"dataset": ds, "model": m, "step": step, "lr": c["lr"], "dropout": c["dropout"],
                                 "wd": c["wd"], "noise": c.get("noise"), "val_rmse": r["val_rmse"],
                                 "train_rmse_eval": r["train_rmse_eval"], "best_epoch": r["best_epoch"],
                                 "epochs_run": r["epochs_run"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    meta = ts.load_frozen(args.out)
    with open(os.path.join(args.out, grid.FROZEN)) as f:
        main_meta = json.load(f)
    df = runs(args.out, meta, main_meta)
    decisions, students = [], []
    for ds in ts.DATASETS:
        d, s = decide(df, ds)
        decisions.append(d)
        students += s
    table = df.groupby(["dataset", "model"]).agg(
        val=("val_rmse", "mean"), val_sd=("val_rmse", "std"), train=("train_rmse_eval", "mean"),
        best_epoch_median=("best_epoch", "median"), hit_cap=("epochs_run", lambda e: int((e >= ts.MAX_EPOCHS).sum())),
        val_s7=("val_rmse_s7", "mean"), val_s7_sd=("val_rmse_s7", "std")).reset_index()
    table["gain_vs_s7"] = table.val - table.val_s7
    table.to_csv(os.path.join(args.out, "teacher_search_table.csv"), index=False)
    trials = trial_rows(args.out, meta)
    trials.to_csv(os.path.join(args.out, "teacher_search_trials.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        text = ("Section 19 (validation only)\n\nChosen settings\n%s\n\nSeeds %s\n%s\n\nDecision (section 19.5)\n%s\n\n"
                "Teacher lead over each student\n%s\n\nSeed-0 trials\n%s\n") % (
            json.dumps(meta["settings"], indent=1), ts.SEEDS, table.round(3).to_string(index=False),
            pd.DataFrame(decisions).round(3).to_string(index=False),
            pd.DataFrame(students).round(3).to_string(index=False), trials.round(3).to_string(index=False))
    with open(os.path.join(args.out, "teacher_search_report.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
